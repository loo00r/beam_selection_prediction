"""Reproducible Stage 3 (Class A — Step 3.1) benchmark across cell_median SNR.

Run from repo root:
    .venv/bin/python benchmarks/stage3_class_a.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from telecom import build_dft_codebook, evaluate_model, load_benchmark_data
from telecom.class_a import best_of_probes, noisy_exhaustive_search, probe_plus_local_search
from telecom.pilots import cell_median_noise_var

OUT_CSV = Path(__file__).resolve().parents[1] / "results" / "stage3_step31.csv"
SNR_GRID = (np.inf, 20.0, 10.0, 0.0)


def main() -> None:
    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    w_cb, _, _ = build_dft_codebook((32, 1), (2, 1))

    tr, te = ds.train_mask, ds.test_mask
    core_rel = ds.test_core_mask[te]
    h_te, g_te, b_te = ds.h[te], ds.gain_db[te], ds.best[te]
    test_best_lin = 10.0 ** (np.max(g_te, axis=1).astype(np.float64) / 10.0)

    print("Cell-median SNR calibration (sigma_n^2 fitted strictly on train):")
    rows = []
    for snr_db in SNR_GRID:
        nv = cell_median_noise_var(ds.gain_db[tr], snr_db)
        tag = "SNR=inf" if np.isinf(snr_db) else f"SNR={int(snr_db)}dB"
        if nv > 0.0:
            local_snr_db = 10.0 * np.log10(test_best_lin / nv)
            q10, q50, q90 = np.quantile(local_snr_db, [0.1, 0.5, 0.9])
            print(
                f"  {tag:8s}: sigma_n^2={nv:.3e} | test post-BF SNR [p10 / p50 / p90] = "
                f"[{q10:+.1f} / {q50:+.1f} / {q90:+.1f}] dB"
            )
        else:
            print(f"  {tag:8s}: sigma_n^2=0.000e+00 (noiseless)")

        methods = [
            ("Noisy Exhaustive DFT-64", 64, noisy_exhaustive_search),
            ("Best of 8 Probes (waveweaver)", 8, best_of_probes),
            ("8 Probes + 7 Local (waveweaver)", 15, probe_plus_local_search),
        ]
        for name, k_pilots, fn in methods:
            # Fresh fixed seed for clean Z1 evaluation; separate RNG for timing repeats
            rows.append(
                evaluate_model(
                    name=name,
                    paradigm="Class-A",
                    predict_fn=lambda f=fn, v=nv: f(h_te, w_cb, v, rng=np.random.default_rng(0)),
                    bench_fn=lambda f=fn, v=nv: f(h_te, w_cb, v, rng=np.random.default_rng(1)),
                    gain_db=g_te,
                    best=b_te,
                    pilots_k=k_pilots,
                    core_mask=core_rel,
                    device="cpu",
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


if __name__ == "__main__":
    main()
