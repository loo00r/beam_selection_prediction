"""Reproducible Stage 4 (Class B — Step 4.4: Temporal LSTM on spatially-disjoint trajectories).

Trains BeamLSTM ONCE on v=10 m/s trajectories with SNR=20 dB local tracking noise
(early stopping on cal), then evaluates against Last-Beam Persistence across:
  - v = 10 m/s at SNR = {inf, 20, 10, 0} dB, horizons h=1 (0.1s) and h=4 (0.4s)
  - Speed shift v = 20 m/s at SNR = 20 dB (without retraining!)
  - Spatial zone diagnostic (near-BS red wedge vs far canyon)

Run from repo root:
    .venv/bin/python benchmarks/stage4_step44_lstm.py
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from telecom import build_dft_codebook, count_parameters, evaluate_model, load_benchmark_data
from telecom.lstm_model import fit_beam_lstm, predict_lstm_horizon_cuda
from telecom.pilots import cell_median_noise_var
from telecom.trajectories import build_street_trajectories, extract_trajectory_features

OUT_CSV = Path(__file__).resolve().parents[1] / "results" / "stage4_step44_lstm.csv"
SEQ_LEN = 8
PRED_LEN = 4


def zone_summary(label: str, pos_target: np.ndarray, gain_db: np.ndarray, chosen: np.ndarray) -> str:
    loss = gain_db.max(axis=1) - gain_db[np.arange(len(chosen)), chosen]
    y = pos_target[:, 1]
    zones = [
        ("NearBS 430-550", (y >= 430) & (y <= 550)),
        ("Wedge 480-510", (y >= 480) & (y <= 510)),
        ("FarN>700", y > 700),
    ]
    parts = [
        f"{z}: {(loss[m] <= 1.0).mean() * 100:5.1f}% ({loss[m].mean():4.2f}dB)"
        for z, m in zones
        if np.any(m)
    ]
    return f"  {label:34s} | " + " | ".join(parts)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5060 Ti is required for Stage 4 Step 4.4.")

    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    nv20 = cell_median_noise_var(ds.gain_db[ds.train_mask], 20.0)

    traj10 = build_street_trajectories(ds, seq_len=SEQ_LEN, pred_len=PRED_LEN, speed_ms=10.0)
    traj20 = build_street_trajectories(ds, seq_len=SEQ_LEN, pred_len=PRED_LEN, speed_ms=20.0)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"v=10 m/s trajectories: train={len(traj10['train'])}, cal={len(traj10['cal'])}, "
        f"test={len(traj10['test'])} | v=20 m/s test={len(traj20['test'])}"
    )

    # Extract train & cal trajectories at v=10 m/s, SNR=20 dB
    x_tr, _ = extract_trajectory_features(
        ds, traj10["train"], w64, seq_len=SEQ_LEN, noise_var=nv20, rng=np.random.default_rng(42)
    )
    x_ca, _ = extract_trajectory_features(
        ds, traj10["cal"], w64, seq_len=SEQ_LEN, noise_var=nv20, rng=np.random.default_rng(43)
    )
    y_tr = ds.best[traj10["train"][:, SEQ_LEN:]]
    y_ca = ds.best[traj10["cal"][:, SEQ_LEN:]]

    trained = fit_beam_lstm(x_tr, y_tr, x_ca, y_ca, device="cuda", seed=0)
    print(
        f"BeamLSTM (2x128) trained in {trained.train_time_s:.2f}s (best_epoch={trained.best_epoch}, "
        f"params={count_parameters(trained.model)})"
    )

    rows = []
    zone_lines: list[str] = []
    eval_cases = [
        ("v10_SNR=inf", traj10, np.inf),
        ("v10_SNR=20dB", traj10, 20.0),
        ("v10_SNR=10dB", traj10, 10.0),
        ("v10_SNR=0dB", traj10, 0.0),
        ("v20_SNR=20dB", traj20, 20.0),
    ]

    for tag, traj_set, snr_db in eval_cases:
        nv = cell_median_noise_var(ds.gain_db[ds.train_mask], snr_db)
        x_te, last_b = extract_trajectory_features(
            ds, traj_set["test"], w64, seq_len=SEQ_LEN, noise_var=nv, rng=np.random.default_rng(0)
        )
        x_te_gpu = torch.from_numpy(x_te).cuda()

        for h_idx in (0, 3):  # h=1 (0.1s ahead) and h=4 (0.4s ahead)
            h_step = h_idx + 1
            tgt_users = traj_set["test"][:, SEQ_LEN + h_idx]
            g_tgt = ds.gain_db[tgt_users]
            b_tgt = ds.best[tgt_users]
            core_tgt = traj_set["test_core_targets"][:, h_idx]

            # 1) Last-Beam Hold persistence baseline (K=0 future pilots)
            rows.append(
                evaluate_model(
                    f"Last-Beam Hold (h={h_step})", "Class-A-Temp",
                    predict_fn=lambda lb=last_b: {"chosen": lb},
                    gain_db=g_tgt, best=b_tgt, pilots_k=0, core_mask=core_tgt,
                    device="cpu", n_params=0, n_warmup=2, n_repeats=10, tag=tag,
                )
            )
            # 2) BeamLSTM (K=0 future pilots, 5 local past tracking beams/step)
            pred_fn = partial(predict_lstm_horizon_cuda, trained, x_te_gpu, h_idx)
            rows.append(
                evaluate_model(
                    f"LSTM 2x128 (h={h_step}, train v10/20dB)", "Class-B",
                    predict_fn=pred_fn,
                    gain_db=g_tgt, best=b_tgt, pilots_k=0, core_mask=core_tgt,
                    device="cuda", n_params=count_parameters(trained.model),
                    train_time_s=trained.train_time_s, n_warmup=10, n_repeats=50, tag=tag,
                )
            )

            if tag in ("v10_SNR=20dB", "v20_SNR=20dB") and h_step == 4:
                pos_tgt = ds.pos[tgt_users]
                zone_lines.append(zone_summary(f"Last-Beam Hold h=4 [{tag}]", pos_tgt, g_tgt, last_b))
                zone_lines.append(zone_summary(f"LSTM 2x128 h=4     [{tag}]", pos_tgt, g_tgt, pred_fn()["chosen"]))

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    cols = [
        "condition", "model", "device", "top1_acc", "top3_acc", "within_1db",
        "mean_loss_db", "p90_loss_db", "core_within_1db", "latency_us_per_user",
        "peak_vram_mb", "n_params",
    ]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 230)
    print("\n" + df[cols].to_string(index=False))

    print("\nSpatial zone diagnostic at horizon h=4 (0.4 s ahead — 4 m @ 10 m/s, 8 m @ 20 m/s):")
    for line in zone_lines:
        print(line)
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
