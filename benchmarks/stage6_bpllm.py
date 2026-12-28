"""Reproducible Stage 6 (Class D — BP-LLM on frozen GPT-2 + Prompt-as-Prefix, CUDA).

Evaluates BP-LLM (adapted from external/Beam-prediction-LLM, arXiv:2408.08707v2) on the
EXACT same spatially-disjoint street trajectories, RNG seeds, SNR levels, and v=10 -> 20 m/s
speed shift as Class B BeamLSTM (benchmarks/stage4_step44_lstm.py):
  1. BP-LLM (GPT-2 6L + PaP)    — full Prompt-as-Prefix model
  2. BP-LLM (GPT-2 6L, w/o PaP) — Prompt-as-Prefix ablation (Fig. 6-7 of arXiv:2408.08707v2)

Also records matched batch-amortized AND true N=1 single-UE CUDA latency plus isolated
PyTorch peak allocated VRAM for BP-LLM (+PaP / w/o PaP) alongside BeamLSTM (2x128), and
saves trainable adapter checkpoints (results/stage6_bpllm_ckpt.pt) for Stage 7 shift tests.

Run from repo root:
    .venv/bin/python benchmarks/stage6_bpllm.py
"""

from __future__ import annotations

import gc
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from telecom import build_dft_codebook, count_parameters, evaluate_model, load_benchmark_data
from telecom.bpllm_model import (
    fit_bpllm,
    predict_bpllm_horizon_cuda,
    trainable_state_dict,
)
from telecom.lstm_model import BeamLSTM
from telecom.pilots import cell_median_noise_var
from telecom.trajectories import build_street_trajectories, extract_trajectory_features

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "results" / "stage6_bpllm.csv"
OUT_ZONES = ROOT / "results" / "stage6_bpllm_zones.csv"
OUT_LATENCY = ROOT / "results" / "stage6_latency_vram.csv"
OUT_CKPT = ROOT / "results" / "stage6_bpllm_ckpt.pt"

SEQ_LEN = 8
PRED_LEN = 4
LLM_LAYERS = 6


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _measure_single_ue_cuda(
    model: torch.nn.Module,
    x_one: torch.Tensor,
    *,
    use_bf16: bool,
    n_warmup: int = 10,
    n_repeats: int = 100,
) -> tuple[float, float]:
    """Measure true N=1 online CUDA inference latency (us/UE) and isolated peak VRAM (MB)."""
    model.eval()
    dev = x_one.device
    with torch.no_grad():
        for _ in range(n_warmup):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _ = model(x_one)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter_ns()
        for _ in range(n_repeats):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _ = model(x_one)
        torch.cuda.synchronize(dev)
        elapsed_ns = time.perf_counter_ns() - t0
        peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2))
    return float(elapsed_ns / n_repeats / 1e3), peak_mb


def _zone_rows(
    model_name: str,
    condition: str,
    pos_target: np.ndarray,
    gain_db: np.ndarray,
    chosen: np.ndarray,
) -> list[dict[str, object]]:
    loss = gain_db.max(axis=1) - gain_db[np.arange(len(chosen)), chosen]
    y = pos_target[:, 1]
    zones = [
        ("NearBS 430-550", (y >= 430) & (y <= 550)),
        ("Wedge 480-510", (y >= 480) & (y <= 510)),
        ("FarN >700", y > 700),
    ]
    out: list[dict[str, object]] = []
    for zname, m in zones:
        if np.any(m):
            out.append(
                {
                    "model": model_name,
                    "condition": condition,
                    "zone": zname,
                    "n_users": int(m.sum()),
                    "within_1db": float(np.mean(loss[m] <= 1.0)),
                    "mean_loss_db": float(np.mean(loss[m])),
                    "p90_loss_db": float(np.quantile(loss[m], 0.90)),
                }
            )
    return out


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5060 Ti is required for Stage 6 BP-LLM.")

    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    nv20 = cell_median_noise_var(ds.gain_db[ds.train_mask], 20.0)

    traj10 = build_street_trajectories(ds, seq_len=SEQ_LEN, pred_len=PRED_LEN, speed_ms=10.0)
    traj20 = build_street_trajectories(ds, seq_len=SEQ_LEN, pred_len=PRED_LEN, speed_ms=20.0)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"Trajectories (identical to Stage 4 LSTM): v10 train={len(traj10['train'])}, "
        f"cal={len(traj10['cal'])}, test={len(traj10['test'])} | v20 test={len(traj20['test'])}"
    )

    # Identical train/cal trajectory noise seeds (42, 43) as stage4_step44_lstm.py
    x_tr, _ = extract_trajectory_features(
        ds, traj10["train"], w64, seq_len=SEQ_LEN, noise_var=nv20, rng=np.random.default_rng(42)
    )
    x_ca, _ = extract_trajectory_features(
        ds, traj10["cal"], w64, seq_len=SEQ_LEN, noise_var=nv20, rng=np.random.default_rng(43)
    )
    y_tr = ds.best[traj10["train"][:, SEQ_LEN:]]
    y_ca = ds.best[traj10["cal"][:, SEQ_LEN:]]

    eval_cases = [
        ("v10_SNR=inf", traj10, np.inf),
        ("v10_SNR=20dB", traj10, 20.0),
        ("v10_SNR=10dB", traj10, 10.0),
        ("v10_SNR=0dB", traj10, 0.0),
        ("v20_SNR=20dB", traj20, 20.0),
    ]
    # Pre-extract deterministic test features once (identical seed=0 as Stage 4 LSTM)
    test_cache: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    for tag, traj_set, snr_db in eval_cases:
        nv = cell_median_noise_var(ds.gain_db[ds.train_mask], snr_db)
        x_te, _ = extract_trajectory_features(
            ds, traj_set["test"], w64, seq_len=SEQ_LEN, noise_var=nv, rng=np.random.default_rng(0)
        )
        test_cache[tag] = (x_te, traj_set)

    rows: list[dict[str, object]] = []
    zone_rows: list[dict[str, object]] = []
    lat_rows: list[dict[str, object]] = []
    ckpt_payload: dict[str, object] = {
        "config": {
            "llm_layers": LLM_LAYERS,
            "seq_len": SEQ_LEN,
            "pred_len": PRED_LEN,
            "in_dim": 8,
            "n_beams": 64,
            "model_id": "openai-community/gpt2",
        },
        "adapters": {},
    }

    # Reference isolated N=1 and B=5898 CUDA profile for Class B BeamLSTM (2x128)
    _clear_cuda()
    x_v10_gpu = torch.from_numpy(test_cache["v10_SNR=20dB"][0]).cuda()
    lstm_ref = BeamLSTM(in_dim=8, hidden_dim=128, num_layers=2, pred_len=4, n_beams=64).cuda().eval()
    lstm_n1_us, lstm_n1_vram = _measure_single_ue_cuda(
        lstm_ref, x_v10_gpu[:1], use_bf16=False, n_warmup=20, n_repeats=200
    )
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(10):
            _ = lstm_ref(x_v10_gpu)
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        for _ in range(50):
            _ = lstm_ref(x_v10_gpu)
        torch.cuda.synchronize()
        lstm_batch_us = float((time.perf_counter_ns() - t0) / 50 / len(x_v10_gpu) / 1e3)
        lstm_batch_vram = float(torch.cuda.max_memory_allocated() / (1024.0**2))
    lat_rows.append(
        {
            "model": "BeamLSTM (2x128, Class B ref)",
            "paradigm": "Class-B",
            "n_params_total": count_parameters(lstm_ref),
            "n_params_trainable": count_parameters(lstm_ref),
            "batch_us_per_user": lstm_batch_us,
            "single_ue_us": lstm_n1_us,
            "infer_vram_n1_mb": lstm_n1_vram,
            "infer_vram_batch_mb": lstm_batch_vram,
            "train_peak_vram_mb": float("nan"),
        }
    )
    del lstm_ref, x_v10_gpu
    _clear_cuda()

    variants = [
        ("pap", "BP-LLM (GPT-2 6L + PaP)", True),
        ("no_pap", "BP-LLM (GPT-2 6L, w/o PaP)", False),
    ]

    for key, label, use_pap in variants:
        _clear_cuda()
        print(f"\n--- Training {label} (use_pap={use_pap}) ---")
        trained = fit_bpllm(
            x_tr,
            y_tr,
            x_ca,
            y_ca,
            llm_layers=LLM_LAYERS,
            use_pap=use_pap,
            pretrained=True,
            lr=1e-3,
            batch_size=256,
            max_epochs=25,
            patience=5,
            seed=0,
            device="cuda",
            verbose=True,
        )
        print(
            f"Done {label}: {trained.train_time_s:.1f}s | best_epoch={trained.best_epoch} | "
            f"total={trained.total_params:,} | trainable={trained.trainable_params:,} | "
            f"train_peak_vram={trained.train_peak_vram_mb:.1f} MB"
        )

        # Save trainable adapter weights ONLY (~40 MB) for Stage 7 cross-BS / O1_60 shift
        ckpt_payload["adapters"][key] = {
            "use_pap": use_pap,
            "best_epoch": trained.best_epoch,
            "train_time_s": trained.train_time_s,
            "state_dict": trainable_state_dict(trained.model),
        }

        # Isolated N=1 latency & VRAM (collect residual training refs first)
        _clear_cuda()
        x_one = torch.from_numpy(test_cache["v10_SNR=20dB"][0][:1]).cuda()
        n1_us, n1_vram = _measure_single_ue_cuda(
            trained.model, x_one, use_bf16=True, n_warmup=10, n_repeats=100
        )
        del x_one

        batch_us_ref = float("nan")
        batch_vram_ref = float("nan")

        for tag, _, _ in eval_cases:
            x_te, traj_set = test_cache[tag]
            x_te_gpu = torch.from_numpy(x_te).cuda()

            for h_idx in (0, 3):  # h=1 (0.1 s) and h=4 (0.4 s)
                h_step = h_idx + 1
                tgt_users = traj_set["test"][:, SEQ_LEN + h_idx]
                g_tgt = ds.gain_db[tgt_users]
                b_tgt = ds.best[tgt_users]
                core_tgt = traj_set["test_core_targets"][:, h_idx]

                pred_fn = partial(predict_bpllm_horizon_cuda, trained, x_te_gpu, h_idx, batch_size=256)
                row = evaluate_model(
                    f"{label} (h={h_step})",
                    "Class-D",
                    predict_fn=pred_fn,
                    gain_db=g_tgt,
                    best=b_tgt,
                    pilots_k=0,
                    core_mask=core_tgt,
                    device="cuda",
                    n_params=trained.total_params,
                    train_time_s=trained.train_time_s,
                    n_warmup=1,
                    n_repeats=3,
                    tag=tag,
                )
                row["n_params_trainable"] = trained.trainable_params
                row["train_peak_vram_mb"] = trained.train_peak_vram_mb
                row["single_ue_latency_us"] = n1_us
                row["infer_vram_n1_mb"] = n1_vram
                row["best_epoch"] = trained.best_epoch
                rows.append(row)

                if tag == "v10_SNR=20dB" and h_step == 4:
                    batch_us_ref = float(row["latency_us_per_user"])
                    batch_vram_ref = float(row["peak_vram_mb"])

                if h_step == 4 and tag in ("v10_SNR=20dB", "v10_SNR=10dB", "v10_SNR=0dB", "v20_SNR=20dB"):
                    pred_h4 = pred_fn()["chosen"]
                    zone_rows.extend(_zone_rows(label, tag, ds.pos[tgt_users], g_tgt, pred_h4))

            del x_te_gpu

        lat_rows.append(
            {
                "model": label,
                "paradigm": "Class-D",
                "n_params_total": trained.total_params,
                "n_params_trainable": trained.trainable_params,
                "batch_us_per_user": batch_us_ref,
                "single_ue_us": n1_us,
                "infer_vram_n1_mb": n1_vram,
                "infer_vram_batch_mb": batch_vram_ref,
                "train_peak_vram_mb": trained.train_peak_vram_mb,
            }
        )
        del trained
        _clear_cuda()

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df_zones = pd.DataFrame(zone_rows)
    df_lat = pd.DataFrame(lat_rows)

    df.to_csv(OUT_CSV, index=False)
    df_zones.to_csv(OUT_ZONES, index=False)
    df_lat.to_csv(OUT_LATENCY, index=False)
    torch.save(ckpt_payload, OUT_CKPT)

    pd.set_option("display.max_columns", 22)
    pd.set_option("display.width", 240)
    cols = [
        "condition", "model", "top1_acc", "top3_acc", "within_1db", "mean_loss_db",
        "p90_loss_db", "core_within_1db", "latency_us_per_user", "single_ue_latency_us",
        "peak_vram_mb", "train_peak_vram_mb", "n_params", "n_params_trainable",
    ]
    print("\n=== Stage 6 BP-LLM Results ===")
    print(df[cols].to_string(index=False))
    print("\n=== Latency & VRAM Profile (Batch vs True N=1, PyTorch Allocated) ===")
    print(df_lat.to_string(index=False))
    print("\n=== Spatial Zone Breakdown at h=4 ===")
    print(df_zones.to_string(index=False))
    print(f"\nSaved: {OUT_CSV}, {OUT_ZONES}, {OUT_LATENCY}, {OUT_CKPT}")


if __name__ == "__main__":
    main()
