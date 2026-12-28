"""Reproducible Stage 4 (Class B — Step 4.3: RFF & ISOMAP Channel Charting, arXiv:2312.02239).

Evaluates:
  1) Position (K=0): RFF-Linear & RFF-MLP (tests whether RFF mitigates MLP spectral bias in wedge)
  2) Channel Charting ISOMAP (8 probes -> 2D pseudo-coords, K=8): 1-NN & RFF-MLP across SNR
  3) Fixed 8-probe noise-aware ablation (train at SNR=20 dB): RFF-Linear & RFF-MLP across SNR
     (separates noise-aware training from DLCB's learned probing beams)

Run from repo root:
    .venv/bin/python benchmarks/stage4_step43_rff_cc.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from telecom import build_dft_codebook, count_parameters, evaluate_model, load_benchmark_data
from telecom.class_a import PROBES_8
from telecom.class_b import fit_1nn, geo_features, predict_1nn, probe_features
from telecom.pilots import cell_median_noise_var, measure_pilots
from telecom.rff_cc import (
    fit_isomap_chart,
    fit_rff_classifier,
    predict_rff_topk,
    transform_isomap_chart,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "results" / "stage4_step43_rff_cc.csv"
OUT_CHART = ROOT / "results" / "stage4_cc_isomap.npz"
SNR_GRID = (np.inf, 20.0, 10.0, 0.0)


def zone_line(label: str, pos_te: np.ndarray, gain_db: np.ndarray, chosen: np.ndarray) -> str:
    loss = gain_db.max(axis=1) - gain_db[np.arange(len(chosen)), chosen]
    y = pos_te[:, 1]
    zones = [
        ("NearBS", (y >= 430) & (y <= 550)),
        ("Wedge", (y >= 480) & (y <= 510)),
        ("FarN", y > 700),
    ]
    parts = [f"{z}: {(loss[m] <= 1.0).mean() * 100:5.1f}% ({loss[m].mean():4.2f}dB)" for z, m in zones]
    return f"  {label:34s} | " + " | ".join(parts)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5060 Ti is required for Stage 4 Step 4.3.")

    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    tr, cal, te = ds.train_mask, ds.cal_mask, ds.test_mask
    core_rel = ds.test_core_mask[te]
    h_te, g_te, b_te, pos_te = ds.h[te], ds.gain_db[te], ds.best[te], ds.pos[te]
    nv20 = cell_median_noise_var(ds.gain_db[tr], 20.0)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    rows = []
    zones: list[str] = []

    # 1) Position-based RFF (K=0): RFF-Linear vs RFF-MLP (compare against Step 4.1 MLP pos)
    x_tr_pos = geo_features(ds.pos[tr], ds.bs_pos)
    x_ca_pos = geo_features(ds.pos[cal], ds.bs_pos)
    x_te_pos = geo_features(pos_te, ds.bs_pos)

    for nm, kind, n_rff in (
        ("RFF-Linear (pos)", "linear", 256),
        ("RFF-MLP (pos)", "mlp", 64),
    ):
        tr_rff = fit_rff_classifier(
            x_tr_pos, ds.best[tr], x_ca_pos, ds.best[cal],
            kind=kind, n_rff=n_rff, sigma_grid=(0.1, 0.3, 0.7, 1.5), seed=0, device="cuda",
        )
        print(f"  {nm:28s}: best sigma={tr_rff.sigma}, ep={tr_rff.best_epoch}, train={tr_rff.train_time_s:.2f}s")
        row = evaluate_model(
            nm, "Class-B",
            predict_fn=lambda m=tr_rff: predict_rff_topk(m, x_te_pos),
            gain_db=g_te, best=b_te, pilots_k=0, core_mask=core_rel,
            device="cuda", n_params=count_parameters(tr_rff.model),
            train_time_s=tr_rff.train_time_s, n_warmup=10, n_repeats=50, tag="SNR=inf",
        )
        rows.append(row)
        zones.append(zone_line(nm, pos_te, g_te, predict_rff_topk(tr_rff, x_te_pos)["chosen"]))

    # 2) Channel Charting ISOMAP from 8 probes (train SNR=20 dB) -> 2D pseudo-coords
    rng_tr = np.random.default_rng(42)
    rng_ca = np.random.default_rng(43)
    x_tr_p20 = probe_features(measure_pilots(ds.h[tr], w64[PROBES_8], nv20, rng=rng_tr))
    x_ca_p20 = probe_features(measure_pilots(ds.h[cal], w64[PROBES_8], nv20, rng=rng_ca))

    chart = fit_isomap_chart(x_tr_p20, n_components=2, n_neighbors=15, max_landmarks=2500, seed=0)
    z_tr = transform_isomap_chart(chart, x_tr_p20)
    z_ca = transform_isomap_chart(chart, x_ca_p20)
    print(f"  ISOMAP Channel Chart (2500 landmarks -> 2D) fitted in {chart.fit_time_s:.2f}s")

    knn_cc, mu_cc, std_cc, t_knn_cc = fit_1nn(z_tr, ds.best[tr])
    rff_cc = fit_rff_classifier(
        z_tr, ds.best[tr], z_ca, ds.best[cal],
        kind="mlp", n_rff=64, sigma_grid=(0.1, 0.3, 0.7, 1.5), seed=0, device="cuda",
    )
    print(f"  CC-ISOMAP + RFF-MLP         : best sigma={rff_cc.sigma}, ep={rff_cc.best_epoch}, train={rff_cc.train_time_s:.2f}s")

    # 3) Direct fixed 8-probe RFF-Linear & RFF-MLP (trained at SNR=20 dB -> isolates learned probes)
    rff_lin_p = fit_rff_classifier(
        x_tr_p20, ds.best[tr], x_ca_p20, ds.best[cal],
        kind="linear", n_rff=256, sigma_grid=(0.1, 0.3, 0.7), seed=0, device="cuda",
    )
    rff_mlp_p = fit_rff_classifier(
        x_tr_p20, ds.best[tr], x_ca_p20, ds.best[cal],
        kind="mlp", n_rff=64, sigma_grid=(0.1, 0.3, 0.7), seed=0, device="cuda",
    )
    print(f"  RFF-Linear (8 probes, 20dB) : best sigma={rff_lin_p.sigma}, ep={rff_lin_p.best_epoch}, train={rff_lin_p.train_time_s:.2f}s")
    print(f"  RFF-MLP (8 probes, 20dB)    : best sigma={rff_mlp_p.sigma}, ep={rff_mlp_p.best_epoch}, train={rff_mlp_p.train_time_s:.2f}s")

    # Save 2D ISOMAP embeddings for notebook visualization
    z_te_20 = transform_isomap_chart(
        chart, probe_features(measure_pilots(h_te, w64[PROBES_8], nv20, rng=np.random.default_rng(0)))
    )
    OUT_CHART.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_CHART, z_tr=z_tr, z_te_20=z_te_20, pos_tr=ds.pos[tr], pos_te=pos_te,
        best_tr=ds.best[tr], best_te=b_te,
    )

    for snr_db in SNR_GRID:
        nv = cell_median_noise_var(ds.gain_db[tr], snr_db)
        tag = "SNR=inf" if np.isinf(snr_db) else f"SNR={int(snr_db)}dB"

        # Pre-generate test probes with fixed seed=0 for Z1, seed=1 for timing
        def _probe_feats(v: float, seed: int) -> np.ndarray:
            return probe_features(measure_pilots(h_te, w64[PROBES_8], v, rng=np.random.default_rng(seed)))

        # CC-ISOMAP + 1-NN (CPU, includes out-of-sample ISOMAP transform latency!)
        def make_cc_1nn(v: float, seed: int):
            def _fn() -> dict[str, np.ndarray]:
                z = transform_isomap_chart(chart, _probe_feats(v, seed))
                return {"chosen": predict_1nn(knn_cc, mu_cc, std_cc, z)}

            return _fn

        rows.append(
            evaluate_model(
                "CC-ISOMAP + 1-NN (8 probes)", "Class-B",
                predict_fn=make_cc_1nn(nv, 0), bench_fn=make_cc_1nn(nv, 1),
                gain_db=g_te, best=b_te, pilots_k=8, core_mask=core_rel,
                device="cpu", n_params=0, train_time_s=chart.fit_time_s + t_knn_cc,
                n_warmup=1, n_repeats=3, tag=tag,
            )
        )

        # CC-ISOMAP + RFF-MLP (CUDA decoder; out-of-sample ISOMAP runs on CPU then CUDA RFF)
        def make_cc_rff(v: float, seed: int):
            def _fn() -> dict[str, np.ndarray]:
                z = transform_isomap_chart(chart, _probe_feats(v, seed))
                return predict_rff_topk(rff_cc, z)

            return _fn

        rows.append(
            evaluate_model(
                "CC-ISOMAP + RFF-MLP (8 probes)", "Class-B",
                predict_fn=make_cc_rff(nv, 0), bench_fn=make_cc_rff(nv, 1),
                gain_db=g_te, best=b_te, pilots_k=8, core_mask=core_rel,
                device="cuda", n_params=count_parameters(rff_cc.model),
                train_time_s=chart.fit_time_s + rff_cc.train_time_s,
                n_warmup=1, n_repeats=3, tag=tag,
            )
        )

        # Direct 8-probe RFF-Linear & RFF-MLP (CUDA)
        for nm, tr_obj in (
            ("RFF-Linear (8 probes, train 20dB)", rff_lin_p),
            ("RFF-MLP (8 probes, train 20dB)", rff_mlp_p),
        ):
            def make_dir(m=tr_obj, v=nv, seed: int = 0):
                def _fn() -> dict[str, np.ndarray]:
                    return predict_rff_topk(m, _probe_feats(v, seed))

                return _fn

            rows.append(
                evaluate_model(
                    nm, "Class-B",
                    predict_fn=make_dir(tr_obj, nv, 0), bench_fn=make_dir(tr_obj, nv, 1),
                    gain_db=g_te, best=b_te, pilots_k=8, core_mask=core_rel,
                    device="cuda", n_params=count_parameters(tr_obj.model),
                    train_time_s=tr_obj.train_time_s, n_warmup=5, n_repeats=25, tag=tag,
                )
            )
            if tag == "SNR=20dB":
                zones.append(zone_line(f"{nm} [20dB]", pos_te, g_te, make_dir(tr_obj, nv, 0)()["chosen"]))

        if tag == "SNR=20dB":
            zones.append(zone_line("CC-ISOMAP + RFF-MLP [20dB]", pos_te, g_te, make_cc_rff(nv, 0)()["chosen"]))

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    cols = [
        "condition", "model", "device", "pilots_k", "top1_acc", "top3_acc", "within_1db",
        "mean_loss_db", "p90_loss_db", "core_within_1db", "core_mean_loss_db",
        "latency_us_per_user", "peak_vram_mb", "n_params",
    ]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 230)
    print("\n" + df[cols].to_string(index=False))

    print("\nSpatial zone diagnostic along RX_1:")
    for line in zones:
        print(line)
    print(f"\nSaved: {OUT_CSV}")
    print(f"Saved: {OUT_CHART}")


if __name__ == "__main__":
    main()
