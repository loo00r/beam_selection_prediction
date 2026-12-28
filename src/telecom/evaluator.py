"""Unified benchmark evaluator measuring (Z1, Z2, Z3, Z4) across all 4 paradigms."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

EPS_GAIN = 1e-30


def compute_z1_metrics(
    gain_db: np.ndarray,
    best: np.ndarray,
    *,
    chosen: np.ndarray | None = None,
    achieved_gain_db: np.ndarray | None = None,
    top3: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Z1 beamforming quality metrics relative to noiseless DFT exhaustive search.

    Pass either discrete codebook indices ``chosen`` (N,) or continuous ``achieved_gain_db`` (N,)
    for grid-free analog methods (e.g. DLGF, DDPG, SAC).
    """
    if (chosen is None) == (achieved_gain_db is None):
        raise ValueError("Provide exactly one of 'chosen' or 'achieved_gain_db'.")

    ideal_db = gain_db.max(axis=1)
    if chosen is not None:
        chosen_arr = np.asarray(chosen, dtype=np.int64)
        pred_db = gain_db[np.arange(len(chosen_arr)), chosen_arr]
        top1_acc = float(np.mean(chosen_arr == best))
    else:
        pred_db = np.asarray(achieved_gain_db, dtype=np.float64)
        top1_acc = float("nan")

    loss_db = ideal_db - pred_db
    out: dict[str, float] = {
        "top1_acc": top1_acc,
        "top3_acc": float(np.mean(np.any(top3 == best[:, None], axis=1)))
        if top3 is not None
        else float("nan"),
        "within_1db": float(np.mean(loss_db <= 1.0)),
        "mean_loss_db": float(np.mean(loss_db)),
        "p90_loss_db": float(np.quantile(loss_db, 0.90)),
        "mean_gain_db": float(np.mean(pred_db)),
    }
    return out


def beam_vectors_to_gain_db(h: np.ndarray, w_pred: np.ndarray) -> np.ndarray:
    """Convert per-user analog beam vectors w_pred (N, M) to achieved gain in dB."""
    w = np.asarray(w_pred, dtype=np.complex64)
    w = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-12)
    proj = np.sum(np.asarray(h, dtype=np.complex64) * w.conj(), axis=1)
    return (10.0 * np.log10(np.abs(proj) ** 2 + EPS_GAIN)).astype(np.float32)


def measure_inference(
    bench_fn: Callable[[], Any],
    n_users: int,
    *,
    device: str = "cpu",
    n_warmup: int = 3,
    n_repeats: int = 10,
) -> tuple[float, float]:
    """Benchmark per-user latency (us) and peak GPU VRAM (MB) strictly on CPU or CUDA."""
    if device == "cpu":
        for _ in range(n_warmup):
            _ = bench_fn()
        t0 = time.perf_counter_ns()
        for _ in range(n_repeats):
            _ = bench_fn()
        elapsed_ns = time.perf_counter_ns() - t0
        peak_vram_mb = 0.0
    elif device == "cuda" or device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Device '{device}' requested, but torch.cuda.is_available() is False."
            )
        cuda_dev = torch.device(device)
        torch.cuda.synchronize(cuda_dev)
        for _ in range(n_warmup):
            _ = bench_fn()
        torch.cuda.synchronize(cuda_dev)
        torch.cuda.reset_peak_memory_stats(cuda_dev)

        t0 = time.perf_counter_ns()
        for _ in range(n_repeats):
            _ = bench_fn()
        torch.cuda.synchronize(cuda_dev)
        elapsed_ns = time.perf_counter_ns() - t0
        peak_vram_mb = float(torch.cuda.max_memory_allocated(cuda_dev) / (1024.0**2))
    else:
        raise ValueError(f"Unsupported device '{device}'. Expected 'cpu', 'cuda', or 'cuda:<idx>'.")

    latency_us = float((elapsed_ns / max(1, n_repeats)) / max(1, n_users) / 1e3)
    return latency_us, peak_vram_mb


def count_parameters(model: Any) -> int:
    """Count parameters (numel) for PyTorch modules (0 for non-PyTorch models)."""
    if isinstance(model, torch.nn.Module):
        return int(sum(p.numel() for p in model.parameters()))
    return 0


def evaluate_model(
    name: str,
    paradigm: str,
    predict_fn: Callable[[], dict[str, np.ndarray]],
    gain_db: np.ndarray,
    best: np.ndarray,
    *,
    pilots_k: float,
    core_mask: np.ndarray | None = None,
    bench_fn: Callable[[], Any] | None = None,
    device: str = "cpu",
    n_params: int = 0,
    train_time_s: float = 0.0,
    n_warmup: int = 3,
    n_repeats: int = 10,
    tag: str = "clean",
) -> dict[str, Any]:
    """Run one model through the unified (Z1, Z2, Z3, Z4) benchmark protocol.

    ``predict_fn()`` is executed once first for clean Z1 quality scoring (so warmup/repeats
    never corrupt stateful or randomized predictions). Pass a separate ``bench_fn`` when
    timing needs an isolated or reset state.
    """
    n_users = len(best)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{device}' requested, but torch.cuda.is_available() is False.")

    pred = predict_fn()
    latency_us, peak_vram_mb = measure_inference(
        bench_fn if bench_fn is not None else predict_fn,
        n_users=n_users,
        device=device,
        n_warmup=n_warmup,
        n_repeats=n_repeats,
    )

    chosen = pred.get("chosen")
    ach_db = pred.get("achieved_gain_db")
    top3 = pred.get("top3")

    z1_all = compute_z1_metrics(gain_db, best, chosen=chosen, achieved_gain_db=ach_db, top3=top3)
    row: dict[str, Any] = {
        "model": name,
        "paradigm": paradigm,
        "condition": tag,
        "n_test": int(n_users),
        # Z1 — Quality (all test)
        **z1_all,
        # Z2 — Pilot overhead
        "pilots_k": float(pilots_k),
        # Z3 — Latency & training time
        "latency_us_per_user": latency_us,
        "train_time_s": float(train_time_s),
        # Z4 — Hardware footprint
        "peak_vram_mb": peak_vram_mb,
        "n_params": int(n_params),
        "device": device,
    }

    if core_mask is not None and np.any(core_mask):
        z1_core = compute_z1_metrics(
            gain_db[core_mask],
            best[core_mask],
            chosen=chosen[core_mask] if chosen is not None else None,
            achieved_gain_db=ach_db[core_mask] if ach_db is not None else None,
            top3=top3[core_mask] if top3 is not None else None,
        )
        row["core_top1_acc"] = z1_core["top1_acc"]
        row["core_within_1db"] = z1_core["within_1db"]
        row["core_mean_loss_db"] = z1_core["mean_loss_db"]

    return row
