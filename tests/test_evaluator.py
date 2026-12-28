"""Unit tests for canonical dataset split and unified (Z1, Z2, Z3, Z4) evaluator."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from telecom.dataset import load_benchmark_data, random_split, tile_split
from telecom.evaluator import (
    beam_vectors_to_gain_db,
    compute_z1_metrics,
    count_parameters,
    evaluate_model,
)


def test_compute_z1_metrics_exact_hand_values() -> None:
    """Matches waveweaver's hand-calculated metrics test."""
    g = np.array([[0.0, -1.0, -5.0], [-2.0, 0.0, -0.5]], dtype=np.float32)
    best = np.array([0, 1], dtype=np.int16)
    m = compute_z1_metrics(
        g, best, chosen=np.array([1, 1]), top3=np.array([[2, 1, 0], [1, 0, 2]])
    )
    assert m["top1_acc"] == pytest.approx(0.5)
    assert m["top3_acc"] == pytest.approx(1.0)
    assert m["mean_loss_db"] == pytest.approx(0.5)
    assert m["within_1db"] == pytest.approx(1.0)


def test_grid_free_beam_vector_evaluation() -> None:
    """Matched filter vector must achieve MRT >= DFT gain (loss <= 0 dB)."""
    rng = np.random.default_rng(1)
    h = (rng.standard_normal((16, 32)) + 1j * rng.standard_normal((16, 32))).astype(np.complex64)
    w_mrt = h / np.linalg.norm(h, axis=1, keepdims=True)
    mrt_db = beam_vectors_to_gain_db(h, w_mrt)
    expected_db = 10.0 * np.log10(np.sum(np.abs(h) ** 2, axis=1) + 1e-30)
    assert np.allclose(mrt_db, expected_db, atol=1e-4)


def test_tile_split_and_canonical_loader_invariants() -> None:
    ds = load_benchmark_data()
    assert ds.h.shape == (20387, 32)
    assert ds.gain_db.shape == (20387, 64)
    assert set(ds.best[ds.test_mask]) - set(ds.best[ds.train_mask]) == set()

    # Tile integrity check (exact waveweaver invariant)
    tiles = np.floor(ds.pos / 30.0).astype(int)
    for t in np.unique(tiles, axis=0):
        assert len(set(ds.split[(tiles == t).all(axis=1)])) == 1

    # Core mask must strictly satisfy dist to (train | cal) >= 5.0 m
    seen_mask = ds.train_mask | ds.cal_mask
    d_core, _ = cKDTree(ds.pos[seen_mask]).query(ds.pos[ds.test_core_mask], k=1)
    assert float(d_core.min()) >= 5.0
    assert int(ds.test_core_mask.sum()) == 2654

    # Random split control proportions
    r = random_split(50_000, seed=0)
    assert float(np.mean(r == "train")) == pytest.approx(0.6, abs=0.01)


def test_evaluate_model_cpu_and_cuda_z1_to_z4() -> None:
    ds = load_benchmark_data()
    te = ds.test_mask
    core_rel = ds.test_core_mask[te]

    # CPU noiseless exhaustive reference -> 0.0 dB loss, 100% Top-1
    row_cpu = evaluate_model(
        name="Noiseless Exhaustive DFT-64",
        paradigm="Reference",
        predict_fn=lambda: {"chosen": ds.best[te]},
        gain_db=ds.gain_db[te],
        best=ds.best[te],
        pilots_k=64,
        core_mask=core_rel,
        device="cpu",
        n_warmup=1,
        n_repeats=3,
    )
    assert row_cpu["top1_acc"] == pytest.approx(1.0)
    assert row_cpu["mean_loss_db"] == pytest.approx(0.0, abs=1e-6)
    assert row_cpu["core_mean_loss_db"] == pytest.approx(0.0, abs=1e-6)
    assert row_cpu["latency_us_per_user"] > 0.0
    assert row_cpu["peak_vram_mb"] == 0.0

    # CUDA timing + VRAM tracking must run strictly on RTX 5060 Ti
    assert torch.cuda.is_available(), "RTX 5060 Ti CUDA must be available on this bench"
    layer = torch.nn.Linear(32, 64).cuda().eval()
    x_gpu = torch.randn(256, 32, device="cuda")

    @torch.no_grad()
    def pred_gpu() -> dict[str, np.ndarray]:
        logits = layer(x_gpu)
        return {"chosen": logits.argmax(dim=1).cpu().numpy()}

    row_gpu = evaluate_model(
        name="CUDA Smoke Linear",
        paradigm="SmokeTest",
        predict_fn=pred_gpu,
        gain_db=ds.gain_db[te][:256],
        best=ds.best[te][:256],
        pilots_k=0,
        device="cuda",
        n_params=count_parameters(layer),
        n_warmup=2,
        n_repeats=5,
    )
    assert row_gpu["device"] == "cuda"
    assert row_gpu["n_params"] == 32 * 64 + 64
    assert row_gpu["latency_us_per_user"] > 0.0
    assert row_gpu["peak_vram_mb"] > 0.0
    assert len(tile_split(ds.pos, 30.0)) == len(ds.pos)


def test_cuda_unavailable_raises_instead_of_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    g = np.zeros((4, 3), dtype=np.float32)
    b = np.zeros(4, dtype=np.int16)
    with pytest.raises(RuntimeError, match="cuda"):
        evaluate_model(
            name="MustFailOnNoCUDA",
            paradigm="SmokeTest",
            predict_fn=lambda: {"chosen": b},
            gain_db=g,
            best=b,
            pilots_k=0,
            device="cuda",
        )


def test_evaluate_model_scores_first_clean_call_not_last_repeat() -> None:
    """Quality Z1 must come from the initial predict_fn() call, isolated from timing repeats."""
    g = np.array([[0.0, -10.0], [-10.0, 0.0]], dtype=np.float32)
    best = np.array([0, 1], dtype=np.int16)
    calls = {"n": 0}

    def stateful_predict() -> dict[str, np.ndarray]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"chosen": best.copy()}
        return {"chosen": np.array([1, 0], dtype=np.int16)}  # corrupted on subsequent calls

    row = evaluate_model(
        name="StatefulCheck",
        paradigm="SmokeTest",
        predict_fn=stateful_predict,
        gain_db=g,
        best=best,
        pilots_k=0,
        device="cpu",
        n_warmup=2,
        n_repeats=3,
    )
    assert calls["n"] == 1 + 2 + 3
    assert row["top1_acc"] == pytest.approx(1.0)
    assert row["mean_loss_db"] == pytest.approx(0.0)

    # Separate bench_fn must isolate predict_fn to exactly 1 call
    pred_calls = {"n": 0}
    bench_calls = {"n": 0}

    def once_predict() -> dict[str, np.ndarray]:
        pred_calls["n"] += 1
        return {"chosen": best.copy()}

    def isolated_bench() -> None:
        bench_calls["n"] += 1

    evaluate_model(
        name="IsolatedBench",
        paradigm="SmokeTest",
        predict_fn=once_predict,
        bench_fn=isolated_bench,
        gain_db=g,
        best=best,
        pilots_k=0,
        device="cpu",
        n_warmup=2,
        n_repeats=4,
    )
    assert pred_calls["n"] == 1
    assert bench_calls["n"] == 2 + 4
