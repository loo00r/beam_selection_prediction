"""Reproducible Stage 5 Step 5.2 benchmark: RSSI-only RL Codebooks (DDPG vs SAC on CUDA).

Trains 4-bit constant-modulus analog codebooks (K=8, K=12) strictly from RSSI feedback
on train users using:
  - DDPG (adapted from external/Codebook_Learning_RL, Zhang et al. IEEE TWC 2021)
  - SAC  (stochastic twin-critic RL, Nechi et al. arXiv:2603.19930, IEEE ICC 2026)
under both clean feedback (0%) and 40% corrupted feedback (K=12 resilience test), alongside
the theoretical 4-bit eigenvector cluster upper bound.

Outputs:
  - results/stage5_step52_rl.csv          (unified Z1..Z4 metrics + EGC% + train metadata)
  - results/stage5_step52_zones.csv       (spatial breakdown incl. unseen red wedge & FarN)
  - results/stage5_step52_codebooks.npz   (learned Kx32 codebooks + 20 dB test losses)

Run from repo root:
    .venv/bin/python benchmarks/stage5_step52_rl.py
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from telecom import evaluate_model, load_benchmark_data
from telecom.pilots import cell_median_noise_var
from telecom.rl_codebook import (
    cluster_users_by_rssi,
    fit_oracle_cluster_codebook,
    predict_rl_codebook_cuda,
    train_rl_codebook,
)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SNR_GRID: list[tuple[str, float]] = [
    ("SNR=inf", float("inf")),
    ("SNR=20dB", 20.0),
    ("SNR=10dB", 10.0),
    ("SNR=0dB", 0.0),
]
N_STEPS = 1800
SEED = 0


def _zone_masks(pos: np.ndarray) -> list[tuple[str, np.ndarray]]:
    y = pos[:, 1]
    return [
        ("All test", np.ones(len(y), dtype=bool)),
        ("South (<430)", y < 430.0),
        ("NearBS (430-550)", (y >= 430.0) & (y <= 550.0)),
        ("Wedge (480-510)", (y >= 480.0) & (y <= 510.0)),
        ("MidN (550-700)", (y > 550.0) & (y <= 700.0)),
        ("FarN (>700)", y > 700.0),
    ]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5060 Ti is required for Stage 5 Step 5.2.")
    RES.mkdir(parents=True, exist_ok=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    tr, te = ds.train_mask, ds.test_mask
    h_tr, g_tr = ds.h[tr], ds.gain_db[tr]
    h_te, g_te, b_te, pos_te = ds.h[te], ds.gain_db[te], ds.best[te], ds.pos[te]
    core_rel = ds.test_core_mask[te]
    ideal_te = g_te.max(axis=1)
    egc_mean_db = float(np.mean(10.0 * np.log10((np.sum(np.abs(h_te), axis=1) ** 2) / 32.0 + 1e-30)))
    h_te_gpu = torch.from_numpy(h_te.astype(np.complex64)).cuda()

    # Step 1: Unsupervised RSSI-only KMeans clustering on train for K=8 and K=12
    clusters_by_k = {
        k: cluster_users_by_rssi(h_tr, n_clusters=k, n_sense=30, n_bits=4, seed=SEED)
        for k in (8, 12)
    }

    # Step 2: Train RL codebooks + compute 4-bit Oracle cluster references
    models: list[dict] = []
    saved_npz: dict[str, np.ndarray] = {}

    for k in (8, 12):
        cl = clusters_by_k[k]
        orc_cb, _ = fit_oracle_cluster_codebook(h_tr, cl, n_bits=4)
        saved_npz[f"oracle_k{k}"] = orc_cb
        models.append(
            {
                "name": f"Oracle 4-bit Cluster (K={k})",
                "key": f"oracle_k{k}",
                "paradigm": "Class-C (Ref)",
                "k": k,
                "cb": orc_cb,
                "train_time_s": 0.0,
                "train_vram_mb": 0.0,
                "rl_agent_params": 0,
                "deploy_params": int(k * 32),
                "fb_noise": 0.0,
                "oracle_conv_pct": 100.0,
            }
        )

        fb_levels = (0.0,) if k == 8 else (0.0, 0.4)
        for fb in fb_levels:
            fb_tag = f"fb={int(fb * 100)}%"
            for algo in ("ddpg", "sac"):
                res = train_rl_codebook(
                    h_tr,
                    cl,
                    algo=algo,
                    n_bits=4,
                    n_steps=N_STEPS,
                    fb_noise_std=fb,
                    seed=SEED,
                    device="cuda",
                )
                conv_pct = float(np.mean(res.cluster_gains_true / res.oracle_cluster_gains) * 100.0)
                key = f"{algo}_k{k}_fb{int(fb * 100)}"
                saved_npz[key] = res.codebook
                label = f"{algo.upper()} (K={k}, {fb_tag})"
                print(
                    f"  Trained {label:22s}: {res.train_time_s:5.1f}s | "
                    f"VRAM={res.train_peak_vram_mb:5.1f} MB | "
                    f"cluster_conv={conv_pct:5.1f}% of 4-bit oracle"
                )
                models.append(
                    {
                        "name": label,
                        "key": key,
                        "paradigm": "Class-C (RL)",
                        "k": k,
                        "cb": res.codebook,
                        "train_time_s": res.train_time_s,
                        "train_vram_mb": res.train_peak_vram_mb,
                        "rl_agent_params": res.rl_agent_params,
                        "deploy_params": res.deploy_phase_params,
                        "fb_noise": fb,
                        "oracle_conv_pct": conv_pct,
                    }
                )

    # Step 3: Unified Z1..Z4 evaluation across cell_median SNR in {inf, 20, 10, 0} dB
    rows = []
    zone_rows = []

    for m in models:
        cb_np = m["cb"]
        cb_gpu = torch.from_numpy(cb_np).cuda()

        for snr_tag, snr_db in SNR_GRID:
            nv = cell_median_noise_var(g_tr, snr_db)
            pred_fn = partial(
                predict_rl_codebook_cuda,
                h_test_np=h_te,
                h_test_gpu=h_te_gpu,
                codebook_gpu=cb_gpu,
                codebook_np=cb_np,
                noise_var=nv,
                seed=42,
            )
            row = evaluate_model(
                name=m["name"],
                paradigm=m["paradigm"],
                predict_fn=pred_fn,
                gain_db=g_te,
                best=b_te,
                pilots_k=float(m["k"]),
                core_mask=core_rel,
                device="cuda",
                n_params=m["deploy_params"],
                train_time_s=m["train_time_s"],
                n_warmup=5,
                n_repeats=20,
                tag=snr_tag,
            )
            gap_egc_db = egc_mean_db - float(row["mean_gain_db"])
            row["egc_pct"] = float(100.0 * (10.0 ** (-gap_egc_db / 10.0)))
            row["train_peak_vram_mb"] = m["train_vram_mb"]
            row["rl_agent_params"] = m["rl_agent_params"]
            row["fb_noise_std"] = m["fb_noise"]
            row["oracle_conv_pct"] = m["oracle_conv_pct"]
            rows.append(row)

            if snr_tag in {"SNR=20dB", "SNR=10dB"}:
                ach = pred_fn()["achieved_gain_db"]
                loss_u = (ideal_te - ach).astype(np.float32)
                if snr_tag == "SNR=20dB":
                    saved_npz[f"loss20_{m['key']}"] = loss_u
                for z_lbl, z_mask in _zone_masks(pos_te):
                    lz = loss_u[z_mask]
                    zone_rows.append(
                        {
                            "condition": snr_tag,
                            "model": m["name"],
                            "pilots_k": m["k"],
                            "zone": z_lbl,
                            "n_ue": int(z_mask.sum()),
                            "within_1db": float(np.mean(lz <= 1.0)),
                            "mean_loss_db": float(np.mean(lz)),
                        }
                    )

    df_main = pd.DataFrame(rows)
    df_zones = pd.DataFrame(zone_rows)
    df_main.to_csv(RES / "stage5_step52_rl.csv", index=False)
    df_zones.to_csv(RES / "stage5_step52_zones.csv", index=False)
    np.savez_compressed(RES / "stage5_step52_codebooks.npz", **saved_npz)

    print("\n=== Stage 5 Step 5.2: RSSI-Only RL Codebooks (DDPG vs SAC on RTX 5060 Ti) ===")
    cols = [
        "condition",
        "model",
        "pilots_k",
        "within_1db",
        "mean_loss_db",
        "egc_pct",
        "core_within_1db",
        "oracle_conv_pct",
        "train_time_s",
        "latency_us_per_user",
        "train_peak_vram_mb",
    ]
    print(df_main[cols].round(3).to_string(index=False))

    print("\n=== Spatial Zone Breakdown at SNR=20 dB (Wedge vs FarN) ===")
    piv = df_zones[
        (df_zones["condition"] == "SNR=20dB")
        & (df_zones["zone"].isin(["All test", "South (<430)", "Wedge (480-510)", "FarN (>700)"]))
    ].pivot(index="model", columns="zone", values=["within_1db", "mean_loss_db"])
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
