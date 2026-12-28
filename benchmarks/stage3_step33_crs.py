"""Reproducible Stage 3 (Class A — Step 3.3: Greedy CRS with Conformal Calibration).

Fits greedy max-coverage ranking strictly on train, calibrates prefix size k_hat via
split-conformal prediction on cal (Shafiei, Zhou, Zeng, 2026), and evaluates online probing
over S_{k_hat} across cell_median SNR = {inf, 20, 10, 0} dB.

Run from repo root:
    .venv/bin/python benchmarks/stage3_step33_crs.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from telecom import build_dft_codebook, evaluate_model, load_benchmark_data
from telecom.class_a import calibrate_greedy_crs, greedy_crs_rank, greedy_crs_search
from telecom.pilots import cell_median_noise_var

OUT_CSV = Path(__file__).resolve().parents[1] / "results" / "stage3_step33_crs.csv"
DELTAS = (0.05, 0.10, 0.20)
EPS_DB = 1.0
SNR_GRID = (np.inf, 20.0, 10.0, 0.0)


def main() -> None:
    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    w_cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    tr, cal, te = ds.train_mask, ds.cal_mask, ds.test_mask
    core_rel = ds.test_core_mask[te]
    h_te, g_te, b_te = ds.h[te], ds.gain_db[te], ds.best[te]

    t0 = time.perf_counter()
    ranking = greedy_crs_rank(ds.gain_db[tr], eps_db=EPS_DB)
    rank_time_s = time.perf_counter() - t0

    print(f"Greedy CRS ranking fitted on train (n={tr.sum()}) in {rank_time_s:.3f}s")
    print(f"Top-15 ranked beams: {ranking[:15].tolist()}")

    subsets: list[tuple[float, np.ndarray, int, float]] = []
    for delta in DELTAS:
        tc0 = time.perf_counter()
        subset, k_hat, r_cal = calibrate_greedy_crs(
            ranking, ds.gain_db[cal], eps_db=EPS_DB, delta=delta
        )
        cal_time_s = time.perf_counter() - tc0
        cal_cov = float(np.mean(r_cal <= k_hat))
        subsets.append((delta, subset, k_hat, rank_time_s + cal_time_s))
        print(
            f"  delta={delta:.2f} (target >={100*(1-delta):.0f}%): k_hat={k_hat:2d} pilots "
            f"| cal coverage={cal_cov*100:.2f}% | beams={subset.tolist()}"
        )

    rows = []
    for snr_db in SNR_GRID:
        nv = cell_median_noise_var(ds.gain_db[tr], snr_db)
        tag = "SNR=inf" if np.isinf(snr_db) else f"SNR={int(snr_db)}dB"
        for delta, subset, k_hat, fit_time_s in subsets:
            name = f"Greedy CRS (d={delta:.2f}, K={k_hat})"
            rows.append(
                evaluate_model(
                    name=name,
                    paradigm="Class-A",
                    predict_fn=lambda s=subset, v=nv: greedy_crs_search(
                        h_te, w_cb, s, v, rng=np.random.default_rng(0)
                    ),
                    bench_fn=lambda s=subset, v=nv: greedy_crs_search(
                        h_te, w_cb, s, v, rng=np.random.default_rng(1)
                    ),
                    gain_db=g_te,
                    best=b_te,
                    pilots_k=k_hat,
                    core_mask=core_rel,
                    device="cpu",
                    train_time_s=fit_time_s,
                    n_warmup=3,
                    n_repeats=15,
                    tag=tag,
                )
            )

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    cols = [
        "condition", "model", "pilots_k", "top1_acc", "top3_acc", "within_1db",
        "mean_loss_db", "p90_loss_db", "core_within_1db", "core_mean_loss_db",
        "latency_us_per_user",
    ]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 220)
    print("\n" + df[cols].to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")

    # Exchangeability diagnostic: compare noiseless conformal guarantee on tile vs random split
    print("\nNoiseless conformal coverage check (tile_split vs random_split):")
    for mode in ("tile", "random"):
        ds_m = load_benchmark_data(split_mode=mode, tile_m=30.0, seed=0)
        rk = greedy_crs_rank(ds_m.gain_db[ds_m.train_mask], eps_db=EPS_DB)
        parts = []
        for delta in DELTAS:
            sub, k_h, rc = calibrate_greedy_crs(
                rk, ds_m.gain_db[ds_m.cal_mask], eps_db=EPS_DB, delta=delta
            )
            g_t = ds_m.gain_db[ds_m.test_mask]
            cov_t = float(np.mean((g_t.max(axis=1) - g_t[:, sub].max(axis=1)) <= EPS_DB))
            parts.append(f"d={delta:.2f}: K={k_h:2d} cal={np.mean(rc <= k_h)*100:.1f}% test={cov_t*100:.1f}%")
        print(f"  {mode:6s} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
