"""Reproducible Stage 4 (Class B — Step 4.2: DLCB & DLGF on CUDA, K=8 and K=12).

Trains DLCB (codebook-based) and DLGF (grid-free constant-modulus analog synthesizer)
once with cell_median SNR=20 dB AWGN inside the forward pass (early stopping on cal),
then stress-tests without retraining across SNR = {inf, 20, 10, 0} dB on RTX 5060 Ti.

Run from repo root:
    .venv/bin/python benchmarks/stage4_step42_dlgf.py
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from telecom import count_parameters, evaluate_model, load_benchmark_data
from telecom.dlgf_models import fit_dlcb, fit_dlgf, predict_dlcb_cuda, predict_dlgf_cuda
from telecom.pilots import cell_median_noise_var

OUT_CSV = Path(__file__).resolve().parents[1] / "results" / "stage4_step42_dlgf.csv"
OUT_LOSSES = Path(__file__).resolve().parents[1] / "results" / "stage4_step42_losses_20db.npz"
PROBES_LIST = (8, 12)
TRAIN_SNR_DB = 20.0
SNR_GRID = (np.inf, 20.0, 10.0, 0.0)


def zone_report_from_loss(label: str, pos_te: np.ndarray, loss_db: np.ndarray) -> str:
    y = pos_te[:, 1]
    zones = [
        ("South<430", y < 430),
        ("NearBS 430-550", (y >= 430) & (y <= 550)),
        ("Wedge 480-510", (y >= 480) & (y <= 510)),
        ("MidN 550-700", (y > 550) & (y <= 700)),
        ("FarN>700", y > 700),
    ]
    parts = [
        f"{z}: {(loss_db[m] <= 1.0).mean() * 100:5.1f}% ({loss_db[m].mean():+5.2f}dB)"
        for z, m in zones
    ]
    return f"  {label:28s} | " + " | ".join(parts)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5060 Ti is required for Stage 4 Step 4.2.")

    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    tr, cal, te = ds.train_mask, ds.cal_mask, ds.test_mask
    core_rel = ds.test_core_mask[te]
    h_te, g_te, b_te, pos_te = ds.h[te], ds.gain_db[te], ds.best[te], ds.pos[te]
    ideal_te = g_te.max(axis=1)
    h_te_gpu = torch.from_numpy((h_te / ds.delta_train).astype(np.complex64)).cuda()

    nv_train = cell_median_noise_var(ds.gain_db[tr], TRAIN_SNR_DB)
    print(f"GPU: {torch.cuda.get_device_name(0)} | train AWGN SNR = {TRAIN_SNR_DB:.0f} dB (sigma^2={nv_train:.3e})")

    trained_models = []
    for k_p in PROBES_LIST:
        cb = fit_dlcb(
            ds.h[tr], ds.best[tr], ds.h[cal], ds.best[cal],
            delta_train=ds.delta_train, train_noise_var=nv_train, n_probes=k_p, seed=0, device="cuda",
        )
        gf = fit_dlgf(
            ds.h[tr], ds.h[cal],
            delta_train=ds.delta_train, train_noise_var=nv_train, n_probes=k_p, seed=0, device="cuda",
        )
        print(
            f"  K={k_p:2d}: DLCB trained in {cb.train_time_s:.2f}s (ep {cb.best_epoch}) | "
            f"DLGF trained in {gf.train_time_s:.2f}s (ep {gf.best_epoch})"
        )
        trained_models.append((f"DLCB (K={k_p}, train 20dB)", "cb", k_p, cb))
        trained_models.append((f"DLGF (K={k_p}, train 20dB)", "gf", k_p, gf))

    rows = []
    zone_lines: list[str] = []
    losses_20db: dict[str, np.ndarray] = {}
    idx = np.arange(len(h_te))

    for snr_db in SNR_GRID:
        nv = cell_median_noise_var(ds.gain_db[tr], snr_db)
        tag = "SNR=inf" if np.isinf(snr_db) else f"SNR={int(snr_db)}dB"
        for name, kind, k_p, tr_obj in trained_models:
            if kind == "cb":
                pred_fn = partial(predict_dlcb_cuda, tr_obj, h_te_gpu, nv, seed=0)
                bench_fn = partial(predict_dlcb_cuda, tr_obj, h_te_gpu, nv, seed=1)
            else:
                pred_fn = partial(predict_dlgf_cuda, tr_obj, h_te, h_te_gpu, nv, seed=0)
                bench_fn = partial(predict_dlgf_cuda, tr_obj, h_te, h_te_gpu, nv, seed=1)

            rows.append(
                evaluate_model(
                    name=name,
                    paradigm="Class-B",
                    predict_fn=pred_fn,
                    bench_fn=bench_fn,
                    gain_db=g_te,
                    best=b_te,
                    pilots_k=k_p,
                    core_mask=core_rel,
                    device="cuda",
                    n_params=count_parameters(tr_obj.model),
                    train_time_s=tr_obj.train_time_s,
                    n_warmup=10,
                    n_repeats=50,
                    tag=tag,
                )
            )
            if tag in ("SNR=inf", "SNR=20dB"):
                out = pred_fn()
                if kind == "cb":
                    loss_z = ideal_te - g_te[idx, out["chosen"]]
                else:
                    loss_z = ideal_te - out["achieved_gain_db"]
                if tag == "SNR=20dB":
                    losses_20db[f"{kind}_k{k_p}"] = loss_z.astype(np.float32)
                zone_lines.append(zone_report_from_loss(f"{name[:13]} [{tag}]", pos_te, loss_z))

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    np.savez_compressed(OUT_LOSSES, **losses_20db)

    cols = [
        "condition", "model", "pilots_k", "top1_acc", "top3_acc", "within_1db",
        "mean_loss_db", "p90_loss_db", "core_within_1db", "core_mean_loss_db",
        "latency_us_per_user", "peak_vram_mb", "n_params",
    ]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 230)
    print("\n" + df[cols].to_string(index=False))

    print("\nSpatial zone diagnostic along RX_1 (loss rel. to ideal DFT-64; negative = beats DFT-64):")
    for line in zone_lines:
        print(line)
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
