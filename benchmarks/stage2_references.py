"""Reproducible Stage 2 reference & geometric baselines via the unified evaluator.

Run from repo root:
    .venv/bin/python benchmarks/stage2_references.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from telecom import (
    beam_vectors_to_gain_db,
    build_dft_codebook,
    evaluate_model,
    load_benchmark_data,
)

OUT_CSV = Path(__file__).resolve().parents[1] / "results" / "stage2_references.csv"


def _top3_max(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    top3 = np.argpartition(scores, -3, axis=1)[:, -3:]
    rows = np.arange(len(scores))
    chosen = top3[rows, np.argmax(scores[rows[:, None], top3], axis=1)]
    return chosen, top3


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Stage 2 benchmark verification.")

    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    ds_rnd = load_benchmark_data(split_mode="random", seed=0, core_dist_m=5.0)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"tile split  : train={ds.train_mask.sum()}, cal={ds.cal_mask.sum()}, "
        f"test={ds.test_mask.sum()}, test_core(>=5m to train|cal)={ds.test_core_mask.sum()}, "
        f"delta_train={ds.delta_train:.3e}"
    )
    print(
        f"random split: train={ds_rnd.train_mask.sum()}, cal={ds_rnd.cal_mask.sum()}, "
        f"test={ds_rnd.test_mask.sum()}, test_core(>=5m to train|cal)={ds_rnd.test_core_mask.sum()}, "
        f"delta_train={ds_rnd.delta_train:.3e}"
    )

    te = ds.test_mask
    core_rel = ds.test_core_mask[te]
    h_te, g_te, b_te = ds.h[te], ds.gain_db[te], ds.best[te]
    pos_te, bs = ds.pos[te], ds.bs_pos

    w_cb, u_y, _ = build_dft_codebook((32, 1), (2, 1))
    w_h = w_cb.conj().T

    def pred_dft_cpu() -> dict[str, np.ndarray]:
        chosen, top3 = _top3_max(np.abs(h_te @ w_h) ** 2)
        return {"chosen": chosen, "top3": top3}

    w_gpu = torch.from_numpy(w_h).cuda()
    h_gpu = torch.from_numpy(h_te).cuda()

    @torch.no_grad()
    def pred_dft_cuda() -> dict[str, np.ndarray]:
        power = (h_gpu @ w_gpu).abs().square()
        top3 = torch.topk(power, k=3, dim=1).indices.cpu().numpy()
        return {"chosen": top3[:, 0], "top3": top3}

    def pred_egc() -> dict[str, np.ndarray]:
        w = np.exp(1j * np.angle(h_te)).astype(np.complex64)
        return {"achieved_gain_db": beam_vectors_to_gain_db(h_te, w)}

    def pred_mrt() -> dict[str, np.ndarray]:
        return {"achieved_gain_db": beam_vectors_to_gain_db(h_te, h_te)}

    def make_geo(dz: float):
        def _pred() -> dict[str, np.ndarray]:
            dx = pos_te[:, 0] - bs[0]
            dy = pos_te[:, 1] - bs[1]
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            neg_diff = -np.abs((dy / r)[:, None] - u_y[None, :])
            chosen, top3 = _top3_max(neg_diff)
            return {"chosen": chosen, "top3": top3}

        return _pred

    rows = [
        evaluate_model(
            "Noiseless Exhaustive DFT-64 (CPU)", "Reference", pred_dft_cpu, g_te, b_te,
            pilots_k=64, core_mask=core_rel, device="cpu", n_warmup=5, n_repeats=30,
        ),
        evaluate_model(
            "Noiseless Exhaustive DFT-64 (CUDA)", "Reference", pred_dft_cuda, g_te, b_te,
            pilots_k=64, core_mask=core_rel, device="cuda", n_warmup=10, n_repeats=50,
        ),
        evaluate_model(
            "EGC Upper Bound (Analog)", "Reference", pred_egc, g_te, b_te,
            pilots_k=float("nan"), core_mask=core_rel, device="cpu", n_warmup=3, n_repeats=15,
        ),
        evaluate_model(
            "MRT Upper Bound (Digital)", "Reference", pred_mrt, g_te, b_te,
            pilots_k=float("nan"), core_mask=core_rel, device="cpu", n_warmup=3, n_repeats=15,
        ),
        evaluate_model(
            "3D Geometric Pointing", "Baseline-Geo", make_geo(-4.0), g_te, b_te,
            pilots_k=0, core_mask=core_rel, device="cpu", n_warmup=5, n_repeats=30,
        ),
        evaluate_model(
            "2D Geometric Pointing", "Baseline-Geo", make_geo(0.0), g_te, b_te,
            pilots_k=0, core_mask=core_rel, device="cpu", n_warmup=5, n_repeats=30,
        ),
    ]

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    cols = [
        "model", "device", "pilots_k", "top1_acc", "top3_acc", "within_1db",
        "mean_loss_db", "p90_loss_db", "core_within_1db", "core_mean_loss_db",
        "latency_us_per_user", "peak_vram_mb",
    ]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 220)
    print(df[cols].to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
