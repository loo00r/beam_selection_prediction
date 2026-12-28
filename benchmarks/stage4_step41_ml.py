"""Reproducible Stage 4 (Class B — Step 4.1: 1-NN and CUDA MLP on position & 8 probes).

Evaluates:
  - Position-aided (K = 0): 1-NN (CPU), MLP 128-128 (CUDA) + random_split leakage control
  - 8-probe sweep (K = 8, 10, 11): 1-NN (CPU), MLP 128-128 (CUDA) with k=1,2,3 confirmation
    across cell_median SNR = {inf, 20, 10, 0} dB (trained once on noiseless train probes)
  - Spatial zone diagnostic along RX_1 including the near-BS red wedge (430 <= y <= 550)

Run from repo root:
    .venv/bin/python benchmarks/stage4_step41_ml.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from telecom import build_dft_codebook, count_parameters, evaluate_model, load_benchmark_data
from telecom.class_a import PROBES_8
from telecom.class_b import (
    fit_1nn,
    fit_torch_mlp,
    geo_features,
    predict_1nn,
    predict_mlp_on_probes,
    predict_mlp_topk,
    probe_features,
)
from telecom.pilots import cell_median_noise_var, measure_pilots

OUT_CSV = Path(__file__).resolve().parents[1] / "results" / "stage4_step41.csv"
SNR_GRID = (np.inf, 20.0, 10.0, 0.0)


def zone_report(label: str, pos_te: np.ndarray, gain_db: np.ndarray, chosen: np.ndarray) -> str:
    ideal = gain_db.max(axis=1)
    loss = ideal - gain_db[np.arange(len(chosen)), chosen]
    y = pos_te[:, 1]
    zones = [
        ("South<430", y < 430),
        ("NearBS 430-550", (y >= 430) & (y <= 550)),
        ("Wedge 480-510", (y >= 480) & (y <= 510)),
        ("MidN 550-700", (y > 550) & (y <= 700)),
        ("FarN>700", y > 700),
    ]
    parts = [f"{z}: {(loss[m] <= 1.0).mean() * 100:5.1f}% ({loss[m].mean():4.2f}dB)" for z, m in zones]
    return f"  {label:28s} | " + " | ".join(parts)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5060 Ti is required for Stage 4 Step 4.1.")

    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    tr, cal, te = ds.train_mask, ds.cal_mask, ds.test_mask
    core_rel = ds.test_core_mask[te]
    h_te, g_te, b_te, pos_te = ds.h[te], ds.gain_db[te], ds.best[te], ds.pos[te]

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    rows = []
    zone_lines: list[str] = []

    # 1) Position-aided models (K = 0 pilots)
    x_tr_pos = geo_features(ds.pos[tr], ds.bs_pos)
    x_ca_pos = geo_features(ds.pos[cal], ds.bs_pos)
    x_te_pos = geo_features(pos_te, ds.bs_pos)

    knn_pos, mu_kp, std_kp, t_knn_pos = fit_1nn(x_tr_pos, ds.best[tr])
    mlp_pos = fit_torch_mlp(x_tr_pos, ds.best[tr], x_ca_pos, ds.best[cal], device="cuda", seed=0)
    print(f"MLP (pos) trained in {mlp_pos.train_time_s:.2f}s (best_epoch={mlp_pos.best_epoch})")

    pred_knn_pos = predict_1nn(knn_pos, mu_kp, std_kp, x_te_pos)
    pred_mlp_pos, _ = predict_mlp_topk(mlp_pos, x_te_pos, k=3)
    zone_lines.append(zone_report("1-NN (pos, K=0)", pos_te, g_te, pred_knn_pos))
    zone_lines.append(zone_report("MLP (pos, K=0)", pos_te, g_te, pred_mlp_pos))

    rows.append(
        evaluate_model(
            "1-NN (pos)", "Class-B",
            predict_fn=lambda: {"chosen": predict_1nn(knn_pos, mu_kp, std_kp, x_te_pos)},
            gain_db=g_te, best=b_te, pilots_k=0, core_mask=core_rel,
            device="cpu", n_params=0, train_time_s=t_knn_pos, n_warmup=3, n_repeats=15, tag="SNR=inf",
        )
    )
    rows.append(
        evaluate_model(
            "MLP 128-128 (pos)", "Class-B",
            predict_fn=lambda: dict(zip(("chosen", "top3"), predict_mlp_topk(mlp_pos, x_te_pos, k=3), strict=True)),
            gain_db=g_te, best=b_te, pilots_k=0, core_mask=core_rel,
            device="cuda", n_params=count_parameters(mlp_pos.model),
            train_time_s=mlp_pos.train_time_s, n_warmup=10, n_repeats=50, tag="SNR=inf",
        )
    )

    # 2) 8-probe models trained ONCE on noiseless train probes, stress-tested across SNR
    x_tr_p = probe_features(measure_pilots(ds.h[tr], w64[PROBES_8], 0.0))
    x_ca_p = probe_features(measure_pilots(ds.h[cal], w64[PROBES_8], 0.0))

    knn_p, mu_p, std_p, t_knn_p = fit_1nn(x_tr_p, ds.best[tr])
    mlp_p = fit_torch_mlp(x_tr_p, ds.best[tr], x_ca_p, ds.best[cal], device="cuda", seed=0)
    print(f"MLP (8 probes) trained in {mlp_p.train_time_s:.2f}s (best_epoch={mlp_p.best_epoch})")

    for snr_db in SNR_GRID:
        nv = cell_median_noise_var(ds.gain_db[tr], snr_db)
        tag = "SNR=inf" if np.isinf(snr_db) else f"SNR={int(snr_db)}dB"

        def make_knn_probe(v: float, seed: int):
            def _fn() -> dict[str, np.ndarray]:
                p1 = measure_pilots(h_te, w64[PROBES_8], v, rng=np.random.default_rng(seed))
                return {"chosen": predict_1nn(knn_p, mu_p, std_p, probe_features(p1))}

            return _fn

        rows.append(
            evaluate_model(
                "1-NN (8 probes)", "Class-B",
                predict_fn=make_knn_probe(nv, 0), bench_fn=make_knn_probe(nv, 1),
                gain_db=g_te, best=b_te, pilots_k=8, core_mask=core_rel,
                device="cpu", n_params=0, train_time_s=t_knn_p, n_warmup=3, n_repeats=15, tag=tag,
            )
        )

        for k_conf in (1, 2, 3):
            pilots = 8 if k_conf == 1 else 8 + k_conf
            m_name = "MLP (8 probes)" if k_conf == 1 else f"MLP (8 probes + top-{k_conf})"
            row = evaluate_model(
                m_name, "Class-B",
                predict_fn=lambda v=nv, kc=k_conf: predict_mlp_on_probes(
                    mlp_p, h_te, w64, v, confirm_k=kc, rng=np.random.default_rng(0)
                ),
                bench_fn=lambda v=nv, kc=k_conf: predict_mlp_on_probes(
                    mlp_p, h_te, w64, v, confirm_k=kc, rng=np.random.default_rng(1)
                ),
                gain_db=g_te, best=b_te, pilots_k=pilots, core_mask=core_rel,
                device="cuda", n_params=count_parameters(mlp_p.model),
                train_time_s=mlp_p.train_time_s, n_warmup=5, n_repeats=25, tag=tag,
            )
            rows.append(row)

            if tag in ("SNR=inf", "SNR=20dB") and k_conf in (1, 3):
                out_z = predict_mlp_on_probes(
                    mlp_p, h_te, w64, nv, confirm_k=k_conf, rng=np.random.default_rng(0)
                )
                zone_lines.append(zone_report(f"{m_name} [{tag}]", pos_te, g_te, out_z["chosen"]))

        if tag in ("SNR=inf", "SNR=20dB"):
            out_kz = make_knn_probe(nv, 0)()
            zone_lines.append(zone_report(f"1-NN (8 probes) [{tag}]", pos_te, g_te, out_kz["chosen"]))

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

    print("\nSpatial zone diagnostic along RX_1 (including near-BS red wedge y=480..510):")
    for line in zone_lines:
        print(line)

    # Leakage control (random_split vs tile_split for position models)
    ds_r = load_benchmark_data(split_mode="random", seed=0)
    xtr_r = geo_features(ds_r.pos[ds_r.train_mask], ds_r.bs_pos)
    xca_r = geo_features(ds_r.pos[ds_r.cal_mask], ds_r.bs_pos)
    xte_r = geo_features(ds_r.pos[ds_r.test_mask], ds_r.bs_pos)
    g_r, b_r = ds_r.gain_db[ds_r.test_mask], ds_r.best[ds_r.test_mask]
    knn_r, m_r, s_r, _ = fit_1nn(xtr_r, ds_r.best[ds_r.train_mask])
    p_kr = predict_1nn(knn_r, m_r, s_r, xte_r)
    mlp_r = fit_torch_mlp(xtr_r, ds_r.best[ds_r.train_mask], xca_r, ds_r.best[ds_r.cal_mask], device="cuda", seed=0)
    p_mr, _ = predict_mlp_topk(mlp_r, xte_r, k=3)
    print("\nRandom-split leakage control (K=0 position models):")
    for nm, pr in (("1-NN (pos) [random]", p_kr), ("MLP (pos)  [random]", p_mr)):
        loss_r = g_r.max(axis=1) - g_r[np.arange(len(b_r)), pr]
        print(f"  {nm}: top1={(pr == b_r).mean()*100:.1f}%, <=1dB={(loss_r <= 1.0).mean()*100:.1f}%, mean_loss={loss_r.mean():.3f} dB")
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
