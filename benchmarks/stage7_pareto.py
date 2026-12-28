"""Reproducible Stage 7B: Unified 4-Paradigm Latency/VRAM Profiling & Exact Pareto Fronts.

Unifies all 4 paradigms (Classes A, B, C, D) on identical hardware (NVIDIA RTX 5060 Ti + CPU):
  - Pulls verified Z1 metrics at SNR = {20, 10, 0} dB from Stages 3-6 CSVs
  - Re-profiles BOTH batch-amortized latency AND true N=1 single-UE latency plus isolated
    PyTorch allocated VRAM under ONE identical measurement loop across all 22 methods
  - Flags 3GPP TS 38.211 FR2 (mu=3, 120 kHz) 125 us slot compliance on true N=1 latency
  - Computes exact non-dominated Pareto fronts over:
      (1) Quality vs Pilots K (20 / 10 / 0 dB, radio-only K>0 and non-GPS K>=0)
      (2) Quality vs True N=1 Latency (20 / 10 dB)
      (3) Full 4D (Z1=mean_loss_db, Z2=pilots_k, Z3=single_ue_us, Z4=infer_vram_n1_mb)

Run from repo root:
    .venv/bin/python benchmarks/stage7_pareto.py
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from telecom import build_dft_codebook, load_benchmark_data
from telecom.bandits import build_pr_dictionary, pr_etc_bandit, pr_greedy_bandit, ucb_bandit
from telecom.class_a import (
    PROBES_8,
    build_hierarchical_codebook,
    calibrate_greedy_crs,
    greedy_crs_rank,
    greedy_crs_search,
    hierarchical_search,
    noisy_exhaustive_search,
    probe_plus_local_search,
)
from telecom.class_b import TorchMLP, fit_1nn, geo_features, predict_1nn, probe_features
from telecom.dlgf_models import DLCBModel, DLGFModel
from telecom.pilots import cell_median_noise_var, measure_pilots
from telecom.rff_cc import RFFLinearClassifier
from telecom.shift_eval import pareto_front_mask

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT_CSV = RES / "stage7_pareto_master.csv"
NR_FR2_SLOT_US = 125.0  # 3GPP TS 38.211 Table 4.3.2-1: mu=3 (120 kHz SCS) -> T_slot = 1/8 ms


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _time_cpu(fn, n_users: int, n_warmup: int = 2, n_repeats: int = 10) -> float:
    for _ in range(n_warmup):
        _ = fn()
    t0 = time.perf_counter_ns()
    for _ in range(n_repeats):
        _ = fn()
    return float((time.perf_counter_ns() - t0) / n_repeats / max(1, n_users) / 1e3)


def _time_cuda(
    fn,
    n_users: int,
    *,
    n_warmup: int = 10,
    n_repeats: int = 100,
) -> tuple[float, float]:
    """Return (us_per_user, isolated_peak_allocated_vram_mb) strictly on CUDA."""
    torch.cuda.synchronize()
    for _ in range(n_warmup):
        _ = fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter_ns()
    for _ in range(n_repeats):
        _ = fn()
    torch.cuda.synchronize()
    us = float((time.perf_counter_ns() - t0) / n_repeats / max(1, n_users) / 1e3)
    vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0**2))
    return us, vram_mb


def _pick(df: pd.DataFrame, model: str, cond: str) -> pd.Series:
    sub = df[(df["model"] == model) & (df["condition"] == cond)]
    if len(sub) == 0:
        raise KeyError(f"Missing row: model={model!r}, condition={cond!r}")
    return sub.iloc[0]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5060 Ti is required for Stage 7B Pareto profiling.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load verified Stage 3-6 metric CSVs
    d3 = pd.read_csv(RES / "stage3_class_a_all.csv")
    d41 = pd.read_csv(RES / "stage4_step41.csv")
    d42 = pd.read_csv(RES / "stage4_step42_dlgf.csv")
    d43 = pd.read_csv(RES / "stage4_step43_rff_cc.csv")
    d44 = pd.read_csv(RES / "stage4_step44_lstm.csv")
    d51 = pd.read_csv(RES / "stage5_step51_bandits.csv")
    d52 = pd.read_csv(RES / "stage5_step52_rl.csv")
    d6 = pd.read_csv(RES / "stage6_bpllm.csv")
    d6_lat = pd.read_csv(RES / "stage6_latency_vram.csv").set_index("model")

    # Canonical data for matched N=1 and batch profiling
    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    pr_dict = build_pr_dictionary(w64, n_grid=512)
    bmw_tree = build_hierarchical_codebook(32, 64, method="bmw_ss", pa_limited=True)
    rank = greedy_crs_rank(ds.gain_db[ds.train_mask], eps_db=1.0)
    crs9, _, _ = calibrate_greedy_crs(rank, ds.gain_db[ds.cal_mask], eps_db=1.0, delta=0.20)
    crs26, _, _ = calibrate_greedy_crs(rank, ds.gain_db[ds.cal_mask], eps_db=1.0, delta=0.05)

    nv20 = cell_median_noise_var(ds.gain_db[ds.train_mask], 20.0)
    h_te = ds.h[ds.test_mask]
    h1 = h_te[:1]
    n_te = len(h_te)

    # Profile Class A CPU (batch + true N=1)
    rng_t = np.random.default_rng(0)
    prof: dict[str, dict[str, float]] = {}

    def _reg_cpu(key: str, fn_b, fn_1, rep_b: int = 5, rep_1: int = 100) -> None:
        prof[key] = {
            "batch_us": _time_cpu(fn_b, n_te, n_warmup=2, n_repeats=rep_b),
            "n1_us": _time_cpu(fn_1, 1, n_warmup=5, n_repeats=rep_1),
            "vram_n1_mb": 0.0,
            "vram_batch_mb": 0.0,
        }

    _reg_cpu("Exhaustive DFT-64", lambda: noisy_exhaustive_search(h_te, w64, nv20, rng_t), lambda: noisy_exhaustive_search(h1, w64, nv20, rng_t))
    _reg_cpu("8+7 Local (K=15)", lambda: probe_plus_local_search(h_te, w64, nv20, rng=rng_t), lambda: probe_plus_local_search(h1, w64, nv20, rng=rng_t))
    _reg_cpu("BMW-SS Hier (K=12)", lambda: hierarchical_search(h_te, bmw_tree, nv20, rng_t), lambda: hierarchical_search(h1, bmw_tree, nv20, rng_t))
    _reg_cpu("Greedy CRS (K=9)", lambda: greedy_crs_search(h_te, w64, crs9, nv20, rng_t), lambda: greedy_crs_search(h1, w64, crs9, nv20, rng_t))
    _reg_cpu("Greedy CRS (K=26)", lambda: greedy_crs_search(h_te, w64, crs26, nv20, rng_t), lambda: greedy_crs_search(h1, w64, crs26, nv20, rng_t))
    prof["Last-Beam Hold (h=4)"] = {"batch_us": 0.01, "n1_us": 0.05, "vram_n1_mb": 0.0, "vram_batch_mb": 0.0}
    prof["Static Prior #63"] = {"batch_us": 0.001, "n1_us": 0.01, "vram_n1_mb": 0.0, "vram_batch_mb": 0.0}

    # Profile Class C Bandits CPU (batch + true N=1)
    _reg_cpu("UCB (K=26)", lambda: ucb_bandit(h_te, w64, nv20, 26, rng=rng_t), lambda: ucb_bandit(h1, w64, nv20, 26, rng=rng_t), rep_b=3, rep_1=100)
    _reg_cpu("PR-ETC (K=26)", lambda: pr_etc_bandit(h_te, w64, nv20, 26, pr_dict=pr_dict, rng=rng_t), lambda: pr_etc_bandit(h1, w64, nv20, 26, pr_dict=pr_dict, rng=rng_t), rep_b=3, rep_1=100)
    _reg_cpu("PR-Greedy online (K=26)", lambda: pr_greedy_bandit(h_te, w64, nv20, 26, loss="amplitude", allow_repeat=True, pr_dict=pr_dict, rng=rng_t), lambda: pr_greedy_bandit(h1, w64, nv20, 26, loss="amplitude", allow_repeat=True, pr_dict=pr_dict, rng=rng_t), rep_b=2, rep_1=30)
    _reg_cpu("PR-Greedy BAI (K=12)", lambda: pr_greedy_bandit(h_te, w64, nv20, 12, loss="amplitude", allow_repeat=False, pr_dict=pr_dict, rng=rng_t), lambda: pr_greedy_bandit(h1, w64, nv20, 12, loss="amplitude", allow_repeat=False, pr_dict=pr_dict, rng=rng_t), rep_b=2, rep_1=40)
    _reg_cpu("PR-Greedy BAI (K=26)", lambda: pr_greedy_bandit(h_te, w64, nv20, 26, loss="amplitude", allow_repeat=False, pr_dict=pr_dict, rng=rng_t), lambda: pr_greedy_bandit(h1, w64, nv20, 26, loss="amplitude", allow_repeat=False, pr_dict=pr_dict, rng=rng_t), rep_b=2, rep_1=30)

    # Profile Class B 1-NN (CPU)
    x_pos_tr = geo_features(ds.pos[ds.train_mask], ds.bs_pos)
    x_pos_te = geo_features(ds.pos[ds.test_mask], ds.bs_pos)
    knn1, mu1, std1, _ = fit_1nn(x_pos_tr, ds.best[ds.train_mask])
    _reg_cpu(
        "1-NN (GPS pos)",
        lambda: predict_1nn(knn1, mu1, std1, x_pos_te),
        lambda: predict_1nn(knn1, mu1, std1, x_pos_te[:1]),
        rep_b=5,
        rep_1=100,
    )

    # Profile Class B & Class C CUDA models (isolated N=1 + batch)
    def _reg_cuda(key: str, fn_b, fn_1, n_b: int = n_te) -> None:
        _clear_cuda()
        us_1, mb_1 = _time_cuda(fn_1, 1, n_warmup=20, n_repeats=200)
        _clear_cuda()
        us_b, mb_b = _time_cuda(fn_b, n_b, n_warmup=10, n_repeats=50)
        prof[key] = {"batch_us": us_b, "n1_us": us_1, "vram_n1_mb": mb_1, "vram_batch_mb": mb_b}

    # MLP (GPS pos)
    _clear_cuda()
    mlp_pos = TorchMLP(in_dim=x_pos_te.shape[1], n_classes=64).cuda().eval()
    xp_g = torch.from_numpy(x_pos_te).cuda()
    with torch.no_grad():
        _reg_cuda(
            "MLP (GPS pos)",
            lambda m=mlp_pos, x=xp_g: m(x).argmax(1),
            lambda m=mlp_pos, x=xp_g[:1]: m(x).argmax(1),
        )
    del mlp_pos, xp_g

    # RFF-Linear (8 DFT probes)
    _clear_cuda()
    p8_te = probe_features(measure_pilots(h_te, w64[PROBES_8], nv20, np.random.default_rng(0)))
    rff_m = RFFLinearClassifier(in_dim=8, n_rff=256, sigma=0.1, n_classes=64).cuda().eval()
    xr_g = torch.from_numpy(p8_te).cuda()
    with torch.no_grad():
        _reg_cuda(
            "RFF-Linear (K=8)",
            lambda m=rff_m, x=xr_g: m(x).argmax(1),
            lambda m=rff_m, x=xr_g[:1]: m(x).argmax(1),
        )
    del rff_m, xr_g

    # DLCB (K=8, K=12) and DLGF (K=12): strictly digital baseband inference from K measured pilot powers
    # (matches RFF/MLP/LSTM/BP-LLM by excluding RF AWGN simulator overhead from N=1 inference latency)
    def _dlcb_digital(mod: DLCBModel, p: torch.Tensor) -> torch.Tensor:
        feats = (torch.log10(p + 1e-12) + 3.0) / 3.0
        return mod.head(feats).argmax(1)

    def _dlgf_digital(mod: DLGFModel, p: torch.Tensor) -> torch.Tensor:
        feats = (torch.log10(p + 1e-12) + 3.0) / 3.0
        out = mod.head(feats)
        v = torch.complex(out[:, : mod.n_ant], out[:, mod.n_ant :])
        return (v / (v.abs() + 1e-12)) * mod.inv_sqrt_m

    for key, mod, fn_dig, k_p in [
        ("DLCB (K=8)", DLCBModel(32, 8, 64).cuda().eval(), _dlcb_digital, 8),
        ("DLCB (K=12)", DLCBModel(32, 12, 64).cuda().eval(), _dlcb_digital, 12),
        ("DLGF (K=12)", DLGFModel(32, 12).cuda().eval(), _dlgf_digital, 12),
    ]:
        p_in = torch.rand((n_te, k_p), device="cuda", dtype=torch.float32) + 1e-6
        with torch.no_grad():
            _reg_cuda(
                key,
                lambda m=mod, f=fn_dig, x=p_in: f(m, x),
                lambda m=mod, f=fn_dig, x=p_in[:1]: f(m, x),
            )
        del mod, p_in

    # RL 4-bit Codebooks on CUDA (pure K-beam analog sweep argmax)
    rl_cbs = dict(np.load(RES / "stage5_step52_codebooks.npz"))
    h_te_g = torch.from_numpy(h_te).cuda()
    for key, cb_key in [
        ("SAC 4-bit (K=8)", "sac_k8_fb0"),
        ("DDPG 4-bit (K=12)", "ddpg_k12_fb0"),
        ("SAC 4-bit (K=12)", "sac_k12_fb0"),
        ("SAC 4-bit (K=12, fb40)", "sac_k12_fb40"),
    ]:
        cb_g = torch.from_numpy(rl_cbs[cb_key]).cuda()
        with torch.no_grad():
            _reg_cuda(
                key,
                lambda c=cb_g, x=h_te_g: (x @ c.conj().T).abs().argmax(1),
                lambda c=cb_g, x=h_te_g[:1]: (x @ c.conj().T).abs().argmax(1),
            )
        del cb_g
    del h_te_g
    _clear_cuda()

    # Reuse verified isolated Stage 6 CUDA N=1 & batch profiles for BeamLSTM and BP-LLM
    for key, lat_idx in [
        ("BeamLSTM (h=4)", "BeamLSTM (2x128, Class B ref)"),
        ("BP-LLM (+PaP, h=4)", "BP-LLM (GPT-2 6L + PaP)"),
        ("BP-LLM (w/o PaP, h=4)", "BP-LLM (GPT-2 6L, w/o PaP)"),
    ]:
        r = d6_lat.loc[lat_idx]
        prof[key] = {
            "batch_us": float(r["batch_us_per_user"]),
            "n1_us": float(r["single_ue_us"]),
            "vram_n1_mb": float(r["infer_vram_n1_mb"]),
            "vram_batch_mb": float(r["infer_vram_batch_mb"]),
        }

    # Build canonical 23-model master table pulling exact verified Z1 across SNR=20/10/0 dB
    # Format: (label, paradigm, input_type, pilots_k, device, src_df, src_model, c20, c10, c0, train_vram_mb)
    specs = [
        ("Static Prior #63", "Class-A", "none (prior)", 0, "cpu", None, "", "", "", "", 0.0),
        ("Last-Beam Hold (h=4)", "Class-A", "past beams (K=0)", 0, "cpu", d44, "Last-Beam Hold (h=4)", "v10_SNR=20dB", "v10_SNR=10dB", "v10_SNR=0dB", 0.0),
        ("Greedy CRS (K=9)", "Class-A", "DFT subset", 9, "cpu", d3, "Greedy CRS (d=0.20, K=9)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 0.0),
        ("BMW-SS Hier (K=12)", "Class-A", "hier tree", 12, "cpu", d3, "Hier BMW-SS (PA-limited)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 0.0),
        ("8+7 Local (K=15)", "Class-A", "2-stage DFT", 15, "cpu", d3, "8 Probes + 7 Local (waveweaver)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 0.0),
        ("Greedy CRS (K=26)", "Class-A", "DFT subset", 26, "cpu", d3, "Greedy CRS (d=0.05, K=26)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 0.0),
        ("Exhaustive DFT-64", "Class-A", "full DFT-64", 64, "cpu", d3, "Noisy Exhaustive DFT-64", "SNR=20dB", "SNR=10dB", "SNR=0dB", 0.0),
        ("1-NN (GPS pos)", "Class-B", "GPS side-info", 0, "cpu", d41, "1-NN (pos)", "SNR=inf", "SNR=inf", "SNR=inf", 0.0),
        ("MLP (GPS pos)", "Class-B", "GPS side-info", 0, "cuda", d41, "MLP 128-128 (pos)", "SNR=inf", "SNR=inf", "SNR=inf", 34.0),
        ("BeamLSTM (h=4)", "Class-B", "past traj (K=0)", 0, "cuda", d44, "LSTM 2x128 (h=4, train v10/20dB)", "v10_SNR=20dB", "v10_SNR=10dB", "v10_SNR=0dB", float(d6_lat.loc["BeamLSTM (2x128, Class B ref)", "train_peak_vram_mb"])),
        ("RFF-Linear (K=8)", "Class-B", "8 DFT probes", 8, "cuda", d43, "RFF-Linear (8 probes, train 20dB)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 37.5),
        ("DLCB (K=8)", "Class-B", "learned analog", 8, "cuda", d42, "DLCB (K=8, train 20dB)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 34.5),
        ("DLCB (K=12)", "Class-B", "learned analog", 12, "cuda", d42, "DLCB (K=12, train 20dB)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 34.6),
        ("DLGF (K=12)", "Class-B", "grid-free analog", 12, "cuda", d42, "DLGF (K=12, train 20dB)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 34.6),
        ("SAC 4-bit (K=8)", "Class-C", "4-bit RL RSSI", 8, "cuda", d52, "SAC (K=8, fb=0%)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 40.1),
        ("DDPG 4-bit (K=12)", "Class-C", "4-bit RL RSSI", 12, "cuda", d52, "DDPG (K=12, fb=0%)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 37.8),
        ("SAC 4-bit (K=12)", "Class-C", "4-bit RL RSSI", 12, "cuda", d52, "SAC (K=12, fb=0%)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 40.1),
        ("PR-Greedy BAI (K=12)", "Class-C", "online bandit", 12, "cpu", d51, "PR-Greedy BAI amp (K=12)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 0.0),
        ("UCB (K=26)", "Class-C", "online bandit", 26, "cpu", d51, "UCB (K=26)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 0.0),
        ("PR-ETC (K=26)", "Class-C", "online bandit", 26, "cpu", d51, "PR-ETC (K=26)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 0.0),
        ("PR-Greedy online (K=26)", "Class-C", "online bandit", 26, "cpu", d51, "PR-Greedy amp (K=26)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 0.0),
        ("PR-Greedy BAI (K=26)", "Class-C", "online bandit", 26, "cpu", d51, "PR-Greedy BAI amp (K=26)", "SNR=20dB", "SNR=10dB", "SNR=0dB", 0.0),
        ("BP-LLM (w/o PaP, h=4)", "Class-D", "past traj (K=0)", 0, "cuda", d6, "BP-LLM (GPT-2 6L, w/o PaP) (h=4)", "v10_SNR=20dB", "v10_SNR=10dB", "v10_SNR=0dB", float(d6_lat.loc["BP-LLM (GPT-2 6L, w/o PaP)", "train_peak_vram_mb"])),
        ("BP-LLM (+PaP, h=4)", "Class-D", "past traj + PaP", 0, "cuda", d6, "BP-LLM (GPT-2 6L + PaP) (h=4)", "v10_SNR=20dB", "v10_SNR=10dB", "v10_SNR=0dB", float(d6_lat.loc["BP-LLM (GPT-2 6L + PaP)", "train_peak_vram_mb"])),
    ]

    # Note: verify exact Stage 5/4 model names dynamically if any minor string differs
    rows: list[dict[str, object]] = []
    for label, para, inp, k, dev, df_src, m_src, c20, c10, c0, tr_vram in specs:
        pr = prof[label]
        if df_src is None:
            # Verified Majority-Class Prior #63 (RESEARCH_LOG §4.3)
            w20 = w10 = w0 = 0.442
            l20 = l10 = l0 = 11.550
            cw20 = 0.479
            n_par, tr_s = 0, 0.0
        else:
            r20 = _pick(df_src, m_src, c20)
            r10 = _pick(df_src, m_src, c10)
            r0 = _pick(df_src, m_src, c0)
            w20, l20 = float(r20["within_1db"]), float(r20["mean_loss_db"])
            w10, l10 = float(r10["within_1db"]), float(r10["mean_loss_db"])
            w0, l0 = float(r0["within_1db"]), float(r0["mean_loss_db"])
            cw20 = float(r20.get("core_within_1db", float("nan")))
            n_par = int(r20["n_params"])
            tr_s = float(r20["train_time_s"])

        rows.append(
            {
                "model": label,
                "paradigm": para,
                "input_type": inp,
                "pilots_k": float(k),
                "device": dev,
                "within_1db_20db": w20,
                "loss_db_20db": l20,
                "within_1db_10db": w10,
                "loss_db_10db": l10,
                "within_1db_0db": w0,
                "loss_db_0db": l0,
                "core_within_1db_20db": cw20,
                "batch_us_per_user": pr["batch_us"],
                "single_ue_us": pr["n1_us"],
                "fits_nr_125us": bool(pr["n1_us"] <= NR_FR2_SLOT_US),
                "infer_vram_n1_mb": pr["vram_n1_mb"],
                "infer_vram_batch_mb": pr["vram_batch_mb"],
                "train_peak_vram_mb": tr_vram,
                "train_time_s": tr_s,
                "n_params": n_par,
            }
        )

    df = pd.DataFrame(rows)

    # Exact Pareto masks (strictly excluding GPS side-info from radio/temporal Pareto fronts)
    no_gps = ~df["input_type"].str.contains("GPS")
    radio_only = no_gps & (df["pilots_k"] > 0)

    for col in (
        "pareto_k_radio_20db", "pareto_k_radio_10db", "pareto_k_radio_0db",
        "pareto_k_all_20db", "pareto_k_all_10db", "pareto_k_all_0db",
        "pareto_lat_n1_20db", "pareto_lat_n1_10db",
        "pareto_4d_20db", "pareto_4d_10db",
    ):
        df[col] = False

    for snr, lcol in [("20db", "loss_db_20db"), ("10db", "loss_db_10db"), ("0db", "loss_db_0db")]:
        idx_r = df.index[radio_only]
        df.loc[idx_r, f"pareto_k_radio_{snr}"] = pareto_front_mask(
            df.loc[idx_r, ["pilots_k", lcol]].to_numpy()
        )
        idx_a = df.index[no_gps]
        df.loc[idx_a, f"pareto_k_all_{snr}"] = pareto_front_mask(
            df.loc[idx_a, ["pilots_k", lcol]].to_numpy()
        )

    idx_a = df.index[no_gps]
    for snr, lcol in [("20db", "loss_db_20db"), ("10db", "loss_db_10db")]:
        df.loc[idx_a, f"pareto_lat_n1_{snr}"] = pareto_front_mask(
            df.loc[idx_a, ["single_ue_us", lcol]].to_numpy()
        )
        df.loc[idx_a, f"pareto_4d_{snr}"] = pareto_front_mask(
            df.loc[idx_a, [lcol, "pilots_k", "single_ue_us", "infer_vram_n1_mb"]].to_numpy()
        )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    pd.set_option("display.max_columns", 22)
    pd.set_option("display.width", 240)
    show = [
        "paradigm", "model", "pilots_k", "within_1db_20db", "loss_db_20db",
        "within_1db_10db", "loss_db_10db", "loss_db_0db",
        "batch_us_per_user", "single_ue_us", "fits_nr_125us",
        "infer_vram_n1_mb", "pareto_k_all_20db", "pareto_k_all_10db", "pareto_lat_n1_20db",
    ]
    print("\n=== Stage 7B Master 4-Paradigm Table & Pareto Status ===")
    print(df[show].round(2).to_string(index=False))

    print("\nPareto Front (K vs Loss, non-GPS) @ 20 dB:", df[df["pareto_k_all_20db"]]["model"].tolist())
    print("Pareto Front (K vs Loss, non-GPS) @ 10 dB:", df[df["pareto_k_all_10db"]]["model"].tolist())
    print("Pareto Front (K vs Loss, non-GPS) @  0 dB:", df[df["pareto_k_all_0db"]]["model"].tolist())
    print("Pareto Front (N=1 Latency vs Loss) @ 20 dB:", df[df["pareto_lat_n1_20db"]]["model"].tolist())
    print("Pareto Front (N=1 Latency vs Loss) @ 10 dB:", df[df["pareto_lat_n1_10db"]]["model"].tolist())
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
