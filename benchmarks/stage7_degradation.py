"""Reproducible Stage 7A (Level B): Shared Cross-Condition Degradation & Distribution-Shift Matrix.

Evaluates all 4 paradigms (Classes A, B, C, D) trained ONCE on O1_28 (TX_3 -> RX_1, 20 dB)
ZERO-SHOT (without retraining) across 6 matched physical regimes at domain-median SNR = 20 dB:
  0. Clean_TX3_RX1   — baseline reference (exact Stage 3-5 seeds for 1-to-1 Table 2/4 parity)
  1. Phase_15deg     — Gaussian RF phase mismatch Delta_phi ~ N(0, 15^2 deg), 20 zero-shot boards
  2. Phase_30deg     — Gaussian RF phase mismatch Delta_phi ~ N(0, 30^2 deg), 20 zero-shot boards
  3. CrossBS_TX2     — unseen BS on opposite street side (O1_28 TX_2 -> RX_1, stride-4 sample)
  4. NLoS_RX2_RX3    — strictly NLoS cross-street users (O1_28 TX_3 -> RX_2+RX_3, E-W traj)
  5. CrossFreq_O1_60 — unseen 60 GHz frequency (O1_60 TX_3 -> RX_1, tile-disjoint test split)

Also logs:
  - Receiver AGC vs un-AGC'd comparison for absolute-power DLCB/DLGF under CrossBS/NLoS/O1_60
  - Phase-impairment-adapted SAC (K=12, not zero-shot) trained across ALL 5 boards (seeds 10..14)
  - Per-board std (within_1db_std, mean_loss_db_std) and n_boards in the output CSV
  - Saved Class B model checkpoints (DLCB/DLGF/RFF/LSTM) for unified Stage 7B N=1 profiling

Run from repo root:
    .venv/bin/python benchmarks/stage7_degradation.py
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from telecom import build_dft_codebook, load_benchmark_data
from telecom.bandits import build_pr_dictionary, pr_greedy_bandit
from telecom.bpllm_model import (
    BPLLM,
    TrainedBPLLM,
    load_trainable_state_dict,
    predict_bpllm_horizon_cuda,
)
from telecom.class_a import (
    PROBES_8,
    build_hierarchical_codebook,
    calibrate_greedy_crs,
    greedy_crs_rank,
    greedy_crs_search,
    hierarchical_search,
    noisy_exhaustive_search,
)
from telecom.class_b import probe_features
from telecom.codebook import compute_beam_gains
from telecom.dlgf_models import fit_dlcb, fit_dlgf, predict_dlcb_cuda
from telecom.evaluator import beam_vectors_to_gain_db, compute_z1_metrics
from telecom.lstm_model import fit_beam_lstm, predict_lstm_horizon_cuda
from telecom.pilots import cell_median_noise_var, measure_pilots
from telecom.rff_cc import fit_rff_classifier, predict_rff_topk
from telecom.rl_codebook import cluster_users_by_rssi, predict_rl_codebook, train_rl_codebook
from telecom.shift_eval import (
    apply_phase_impairment,
    build_axis_trajectories,
    extract_shift_trajectory_features,
    load_or_build_shift_dataset,
)
from telecom.trajectories import build_street_trajectories, extract_trajectory_features

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
OUT_CSV = RES_DIR / "stage7_degradation_matrix.csv"
OUT_CLASS_B_CKPT = RES_DIR / "stage7_class_b_models.pt"

SEQ_LEN = 8
PRED_LEN = 4
PHASE_SEEDS_ZS = tuple(range(10, 30))   # 20 independent RF boards for low-SE zero-shot phase stats
PHASE_SEEDS_SAC = (10, 11, 12, 13, 14)  # 5 RF boards for full multi-board phase-adapted SAC stats


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _make_row(
    condition: str,
    model: str,
    paradigm: str,
    pilots_k: float,
    regime: str,
    n_eval: int,
    z1: dict[str, float],
    note: str = "",
    *,
    n_boards: int = 1,
    within_1db_std: float = float("nan"),
    mean_loss_db_std: float = float("nan"),
) -> dict[str, object]:
    return {
        "condition": condition,
        "model": model,
        "paradigm": paradigm,
        "pilots_k": float(pilots_k),
        "regime": regime,
        "n_eval": int(n_eval),
        "n_boards": int(n_boards),
        "top1_acc": float(z1["top1_acc"]),
        "within_1db": float(z1["within_1db"]),
        "within_1db_std": float(within_1db_std),
        "mean_loss_db": float(z1["mean_loss_db"]),
        "mean_loss_db_std": float(mean_loss_db_std),
        "p90_loss_db": float(z1["p90_loss_db"]),
        "mean_gain_db": float(z1["mean_gain_db"]),
        "note": note,
    }


def _agg_z1(z1_list: list[dict[str, float]]) -> tuple[dict[str, float], float, float]:
    keys = ("top1_acc", "top3_acc", "within_1db", "mean_loss_db", "p90_loss_db", "mean_gain_db")
    out: dict[str, float] = {}
    for k in keys:
        vals = [d[k] for d in z1_list]
        out[k] = float("nan") if all(np.isnan(v) for v in vals) else float(np.nanmean(vals))
    w_std = float(np.std([d["within_1db"] for d in z1_list], ddof=1)) if len(z1_list) > 1 else float("nan")
    l_std = float(np.std([d["mean_loss_db"] for d in z1_list], ddof=1)) if len(z1_list) > 1 else float("nan")
    return out, w_std, l_std


def _eval_spatial_suite(
    condition: str,
    h_obs: np.ndarray,
    gain_ref_db: np.ndarray,
    best_ref: np.ndarray,
    *,
    gain_phys_db: np.ndarray,
    h_phys: np.ndarray,
    noise_var: float,
    agc_scale: float,
    w64: np.ndarray,
    bmw_tree: list[np.ndarray],
    crs9: np.ndarray,
    crs26: np.ndarray,
    pr_dict: np.ndarray,
    rff_lin,
    dlcb12,
    dlgf12,
    rl_cbs: dict[str, np.ndarray],
    seed: int = 0,
    include_raw_no_agc: bool = False,
) -> list[dict[str, object]]:
    """Evaluate pilot-based Classes A, B, C on one spatial environment realization."""
    # Freeze read-only copy so Python 3.14 LOAD_FAST_BORROW + NumPy temp elision can NEVER mutate h_obs
    h_obs = np.asarray(h_obs, dtype=np.complex64).copy()
    h_obs.setflags(write=False)
    h_phys = np.asarray(h_phys, dtype=np.complex64).copy()
    h_phys.setflags(write=False)
    n = len(h_obs)
    rows_idx = np.arange(n)

    def _score_discrete(chosen: np.ndarray) -> dict[str, float]:
        ach_db = gain_phys_db[rows_idx, chosen]
        z = compute_z1_metrics(gain_ref_db, best_ref, achieved_gain_db=ach_db)
        z["top1_acc"] = float(np.mean(chosen == best_ref))
        return z

    results: list[tuple[str, str, float, str, dict[str, float], str]] = []

    # --- Class A (exact Stage 3 seed=0 at baseline; offset per board when seed>0) ---
    p_exh = noisy_exhaustive_search(h_obs, w64, noise_var, rng=np.random.default_rng(seed))
    results.append(("Exhaustive DFT-64", "Class-A", 64, "zero-shot", _score_discrete(p_exh["chosen"]), ""))

    p_bmw = hierarchical_search(h_obs, bmw_tree, noise_var, rng=np.random.default_rng(seed))
    results.append(("BMW-SS Hier (K=12)", "Class-A", 12, "zero-shot", _score_discrete(p_bmw["chosen"]), ""))

    p_c9 = greedy_crs_search(h_obs, w64, crs9, noise_var, rng=np.random.default_rng(seed))
    results.append(("Greedy CRS (K=9)", "Class-A", 9, "zero-shot", _score_discrete(p_c9["chosen"]), ""))

    p_c26 = greedy_crs_search(h_obs, w64, crs26, noise_var, rng=np.random.default_rng(seed))
    results.append(("Greedy CRS (K=26)", "Class-A", 26, "zero-shot", _score_discrete(p_c26["chosen"]), ""))

    # --- Class B (spatial probes; exact Stage 4 seed=0 at baseline) ---
    p8 = measure_pilots(h_obs, w64[PROBES_8], noise_var=noise_var, rng=np.random.default_rng(seed))
    x_rff = probe_features(p8)
    p_rff = predict_rff_topk(rff_lin, x_rff)
    results.append(("RFF-Linear (K=8)", "Class-B", 8, "zero-shot", _score_discrete(p_rff["chosen"]), "rel-dB AGC-inv"))

    # AGC-matched DLCB & DLGF (isolates geometric/propagation shift at matched 20 dB SNR)
    h_agc = np.multiply(h_obs, np.float32(agc_scale)).astype(np.complex64)
    nv_agc = float(noise_var) * (agc_scale**2)
    h_agc_gpu = torch.from_numpy(np.divide(h_agc, np.float32(dlcb12.delta_train))).cuda()

    p_dlcb = predict_dlcb_cuda(dlcb12, h_agc_gpu, nv_agc, seed=seed)
    results.append(("DLCB (K=12)", "Class-B", 12, "zero-shot", _score_discrete(p_dlcb["chosen"]), "with AGC" if agc_scale != 1.0 else ""))

    # DLGF returns analog beam w_pred -> measure physical gain on h_phys!
    gen_g = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        w_dlgf = dlgf12.model(h_agc_gpu, nv_agc / (dlgf12.delta_train**2), generator=gen_g).cpu().numpy()
    ach_dlgf = beam_vectors_to_gain_db(h_phys, w_dlgf)
    z_dlgf = compute_z1_metrics(gain_ref_db, best_ref, achieved_gain_db=ach_dlgf)
    results.append(("DLGF (K=12)", "Class-B", 12, "zero-shot", z_dlgf, "with AGC" if agc_scale != 1.0 else ""))
    del h_agc_gpu

    if include_raw_no_agc and abs(agc_scale - 1.0) > 0.05:
        h_raw_gpu = torch.from_numpy(np.divide(h_obs, np.float32(dlcb12.delta_train))).cuda()
        p_dlcb_raw = predict_dlcb_cuda(dlcb12, h_raw_gpu, noise_var, seed=seed)
        results.append(
            ("DLCB (K=12, no-AGC)", "Class-B", 12, "zero-shot-raw", _score_discrete(p_dlcb_raw["chosen"]), f"raw scale x{1/agc_scale:.2f}")
        )
        del h_raw_gpu

    # --- Class C (online bandits + saved 4-bit RL codebooks; exact Stage 5 seeds at baseline) ---
    p_prg12 = pr_greedy_bandit(
        h_obs, w64, noise_var, 12,
        loss="amplitude", allow_repeat=False, pr_dict=pr_dict, rng=np.random.default_rng(seed),
    )
    results.append(("PR-Greedy BAI (K=12)", "Class-C", 12, "online-0train", _score_discrete(p_prg12["chosen"]), ""))

    p_prg26 = pr_greedy_bandit(
        h_obs, w64, noise_var, 26,
        loss="amplitude", allow_repeat=False, pr_dict=pr_dict, rng=np.random.default_rng(seed),
    )
    results.append(("PR-Greedy BAI (K=26)", "Class-C", 26, "online-0train", _score_discrete(p_prg26["chosen"]), ""))

    for rl_key, rl_lbl, k_b in [
        ("ddpg_k12_fb0", "DDPG 4-bit (K=12)", 12),
        ("sac_k12_fb0", "SAC 4-bit (K=12)", 12),
        ("sac_k12_fb40", "SAC 4-bit (K=12, fb40)", 12),
    ]:
        cb = rl_cbs[rl_key]
        # Measure pilots on h_obs, compute physical achieved gain on h_phys (seed+42 matches Stage 5.2)
        pw = measure_pilots(h_obs, cb, noise_var=noise_var, rng=np.random.default_rng(seed + 42))
        pick = np.argmax(pw, axis=1)
        ach = beam_vectors_to_gain_db(h_phys, cb[pick])
        z_rl = compute_z1_metrics(gain_ref_db, best_ref, achieved_gain_db=ach)
        results.append((rl_lbl, "Class-C", k_b, "zero-shot", z_rl, ""))

    return [
        _make_row(condition, m, p, k, reg, n, z, note)
        for m, p, k, reg, z, note in results
    ]


def _eval_temporal_suite(
    condition: str,
    h_obs: np.ndarray,
    gain_ref_db: np.ndarray,
    best_ref: np.ndarray,
    gain_phys_db: np.ndarray,
    seq_idx: np.ndarray,
    *,
    noise_var: float,
    w64: np.ndarray,
    lstm_tr,
    bpllm_pap: TrainedBPLLM,
    bpllm_nopap: TrainedBPLLM,
    seed: int = 0,
) -> list[dict[str, object]]:
    """Evaluate K=0 temporal models (Last-Beam Hold, BeamLSTM, BP-LLM +PaP / w/o PaP) at h=4."""
    x_te, last_b = extract_shift_trajectory_features(
        h_obs, w64, seq_idx, seq_len=SEQ_LEN, noise_var=noise_var, rng=np.random.default_rng(seed)
    )
    tgt = seq_idx[:, SEQ_LEN + 3]  # h=4 (0.4 s ahead)
    g_ref = gain_ref_db[tgt]
    b_ref = best_ref[tgt]
    g_phys = gain_phys_db[tgt]
    n = len(tgt)
    rows_idx = np.arange(n)

    def _score(chosen: np.ndarray) -> dict[str, float]:
        ach_db = g_phys[rows_idx, chosen]
        z = compute_z1_metrics(g_ref, b_ref, achieved_gain_db=ach_db)
        z["top1_acc"] = float(np.mean(chosen == b_ref))
        return z

    x_gpu = torch.from_numpy(x_te).cuda()
    p_lstm = predict_lstm_horizon_cuda(lstm_tr, x_gpu, horizon_idx=3)["chosen"]
    p_pap = predict_bpllm_horizon_cuda(bpllm_pap, x_gpu, horizon_idx=3, batch_size=256)["chosen"]
    p_nopap = predict_bpllm_horizon_cuda(bpllm_nopap, x_gpu, horizon_idx=3, batch_size=256)["chosen"]
    del x_gpu

    return [
        _make_row(condition, "Last-Beam Hold (h=4)", "Class-A", 0, "zero-shot", n, _score(last_b)),
        _make_row(condition, "BeamLSTM (h=4)", "Class-B", 0, "zero-shot", n, _score(p_lstm)),
        _make_row(condition, "BP-LLM (+PaP, h=4)", "Class-D", 0, "zero-shot", n, _score(p_pap)),
        _make_row(condition, "BP-LLM (w/o PaP, h=4)", "Class-D", 0, "zero-shot", n, _score(p_nopap)),
    ]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5060 Ti is required for Stage 7.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. Load canonical O1_28 (TX_3 -> RX_1) and build shift caches (TX_2, NLoS, O1_60)
    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    pr_dict = build_pr_dictionary(w64, n_grid=512)
    bmw_tree = build_hierarchical_codebook(32, 64, method="bmw_ss", pa_limited=True)

    nv20_src = cell_median_noise_var(ds.gain_db[ds.train_mask], 20.0)
    p_ref_src = float(np.median(10.0 ** (np.max(ds.gain_db[ds.train_mask], axis=1).astype(np.float64) / 10.0)))

    # Fit Class A Greedy CRS once on O1_28 TX_3 train/cal (matches Stage 3 Step 3.3: d=0.20->K=9, d=0.05->K=26)
    rank = greedy_crs_rank(ds.gain_db[ds.train_mask], eps_db=1.0)
    crs9, k9, _ = calibrate_greedy_crs(rank, ds.gain_db[ds.cal_mask], eps_db=1.0, delta=0.20)
    crs26, k26, _ = calibrate_greedy_crs(rank, ds.gain_db[ds.cal_mask], eps_db=1.0, delta=0.05)
    assert k9 == 9 and k26 == 26, f"Unexpected CRS sizes: k9={k9}, k26={k26}"
    print(f"Greedy CRS calibrated on O1_28 TX_3: k(delta=0.20)={k9}, k(delta=0.05)={k26}")

    # Fit Class B models ONCE on O1_28 TX_3 train/cal at SNR=20 dB (exact Stage 4 seeds: 42/43)
    print("Training Class B source models once on O1_28 TX_3 (20 dB)...")
    p8_tr = measure_pilots(ds.h[ds.train_mask], w64[PROBES_8], nv20_src, rng=np.random.default_rng(42))
    p8_ca = measure_pilots(ds.h[ds.cal_mask], w64[PROBES_8], nv20_src, rng=np.random.default_rng(43))
    rff_lin = fit_rff_classifier(
        probe_features(p8_tr), ds.best[ds.train_mask],
        probe_features(p8_ca), ds.best[ds.cal_mask],
        kind="linear", n_rff=256, sigma_grid=(0.1,), seed=0, device="cuda",
    )
    dlcb12 = fit_dlcb(
        ds.h[ds.train_mask], ds.best[ds.train_mask],
        ds.h[ds.cal_mask], ds.best[ds.cal_mask],
        delta_train=ds.delta_train, train_noise_var=nv20_src, n_probes=12, seed=0, device="cuda",
    )
    dlgf12 = fit_dlgf(
        ds.h[ds.train_mask], ds.h[ds.cal_mask],
        delta_train=ds.delta_train, train_noise_var=nv20_src, n_probes=12, seed=0, device="cuda",
    )

    traj10_src = build_street_trajectories(ds, seq_len=SEQ_LEN, pred_len=PRED_LEN, speed_ms=10.0)
    x_tr_t, _ = extract_trajectory_features(
        ds, traj10_src["train"], w64, seq_len=SEQ_LEN, noise_var=nv20_src, rng=np.random.default_rng(42)
    )
    x_ca_t, _ = extract_trajectory_features(
        ds, traj10_src["cal"], w64, seq_len=SEQ_LEN, noise_var=nv20_src, rng=np.random.default_rng(43)
    )
    lstm_tr = fit_beam_lstm(
        x_tr_t, ds.best[traj10_src["train"][:, SEQ_LEN:]],
        x_ca_t, ds.best[traj10_src["cal"][:, SEQ_LEN:]],
        device="cuda", seed=0,
    )
    # Save Class B source models for Stage 7B N=1 profiling without retraining
    torch.save(
        {
            "rff_lin": {"state": rff_lin.model.state_dict(), "mu": rff_lin.mu, "std": rff_lin.std, "sigma": rff_lin.sigma},
            "dlcb12": {"state": dlcb12.model.state_dict(), "delta_train": dlcb12.delta_train},
            "dlgf12": {"state": dlgf12.model.state_dict(), "delta_train": dlgf12.delta_train},
            "lstm": {"state": lstm_tr.model.state_dict()},
        },
        OUT_CLASS_B_CKPT,
    )
    print(f"Class B models ready & saved -> {OUT_CLASS_B_CKPT}")

    # Load saved Class C 4-bit RL codebooks (zero retraining!)
    rl_cbs = dict(np.load(RES_DIR / "stage5_step52_codebooks.npz"))
    # Load saved Class D BP-LLM adapters onto frozen GPT-2 6L (zero retraining!)
    bpllm_ckpt = torch.load(RES_DIR / "stage6_bpllm_ckpt.pt", map_location="cpu", weights_only=False)
    m_pap = BPLLM(llm_layers=6, use_pap=True, pretrained=True).cuda().eval()
    load_trainable_state_dict(m_pap, bpllm_ckpt["adapters"]["pap"]["state_dict"])
    bpllm_pap = TrainedBPLLM(m_pap, 0.0, 0.0, 0, 0, 0, "cuda")

    m_nopap = BPLLM(llm_layers=6, use_pap=False, pretrained=True).cuda().eval()
    load_trainable_state_dict(m_nopap, bpllm_ckpt["adapters"]["no_pap"]["state_dict"])
    bpllm_nopap = TrainedBPLLM(m_nopap, 0.0, 0.0, 0, 0, 0, "cuda")
    print("Loaded saved Class C RL codebooks and Class D BP-LLM checkpoints.")

    all_rows: list[dict[str, object]] = []

    # =========================================================================
    # 0. Clean Reference: O1_28 TX_3 -> RX_1 (test split, SNR=20 dB)
    # =========================================================================
    print("\n[0/5] Clean_TX3_RX1 (SNR=20 dB)...")
    h_te = ds.h[ds.test_mask]
    g_te = ds.gain_db[ds.test_mask]
    b_te = ds.best[ds.test_mask]
    all_rows.extend(
        _eval_spatial_suite(
            "Clean_TX3_RX1", h_te, g_te, b_te,
            gain_phys_db=g_te, h_phys=h_te, noise_var=nv20_src, agc_scale=1.0,
            w64=w64, bmw_tree=bmw_tree, crs9=crs9, crs26=crs26, pr_dict=pr_dict,
            rff_lin=rff_lin, dlcb12=dlcb12, dlgf12=dlgf12, rl_cbs=rl_cbs, seed=0,
        )
    )
    all_rows.extend(
        _eval_temporal_suite(
            "Clean_TX3_RX1", ds.h, ds.gain_db, ds.best, ds.gain_db, traj10_src["test"],
            noise_var=nv20_src, w64=w64, lstm_tr=lstm_tr,
            bpllm_pap=bpllm_pap, bpllm_nopap=bpllm_nopap, seed=0,
        )
    )

    # =========================================================================
    # 1 & 2. Hardware RF Phase Impairment (sigma = 15 & 30 deg: 20 ZS / 5 SAC boards)
    # =========================================================================
    for sigma_deg, cond_name in [(15.0, "Phase_15deg"), (30.0, "Phase_30deg")]:
        print(f"\n[Phase] {cond_name} (sigma={sigma_deg:.0f} deg, {len(PHASE_SEEDS_ZS)} zero-shot RF boards)...")
        per_model_z1: dict[tuple[str, str, float, str, str], list[dict[str, float]]] = {}
        per_model_n: dict[tuple[str, str, float, str, str], int] = {}

        for b_idx, p_seed in enumerate(PHASE_SEEDS_ZS):
            h_full_imp = apply_phase_impairment(ds.h, sigma_deg, np.random.default_rng(p_seed))
            g_full_imp = compute_beam_gains(h_full_imp, w64).gain_db
            h_te_imp = h_full_imp[ds.test_mask]
            g_te_imp = g_full_imp[ds.test_mask]

            # Theoretical genie on impaired DFT-64 (isolates pure array decoherence vs selection error)
            genie_ach = g_te_imp.max(axis=1)
            z_genie = compute_z1_metrics(g_te, b_te, achieved_gain_db=genie_ach)
            z_genie["top1_acc"] = float(np.mean(np.argmax(g_te_imp, axis=1) == b_te))
            k_g = ("Genie DFT-64 (impaired)", "Oracle", 64.0, "bound", "pure array decoherence")
            per_model_z1.setdefault(k_g, []).append(z_genie)
            per_model_n[k_g] = len(h_te)

            sp_rows = _eval_spatial_suite(
                cond_name, h_te_imp, g_te, b_te,
                gain_phys_db=g_te_imp, h_phys=h_te_imp, noise_var=nv20_src, agc_scale=1.0,
                w64=w64, bmw_tree=bmw_tree, crs9=crs9, crs26=crs26, pr_dict=pr_dict,
                rff_lin=rff_lin, dlcb12=dlcb12, dlgf12=dlgf12, rl_cbs=rl_cbs, seed=b_idx * 20,
            )
            tm_rows = _eval_temporal_suite(
                cond_name, h_full_imp, ds.gain_db, ds.best, g_full_imp, traj10_src["test"],
                noise_var=nv20_src, w64=w64, lstm_tr=lstm_tr,
                bpllm_pap=bpllm_pap, bpllm_nopap=bpllm_nopap, seed=b_idx * 20,
            )
            for r in sp_rows + tm_rows:
                key = (str(r["model"]), str(r["paradigm"]), float(r["pilots_k"]), str(r["regime"]), str(r["note"]))
                per_model_z1.setdefault(key, []).append(
                    {
                        "top1_acc": float(r["top1_acc"]),
                        "top3_acc": float("nan"),
                        "within_1db": float(r["within_1db"]),
                        "mean_loss_db": float(r["mean_loss_db"]),
                        "p90_loss_db": float(r["p90_loss_db"]),
                        "mean_gain_db": float(r["mean_gain_db"]),
                    }
                )
                per_model_n[key] = int(r["n_eval"])

        for (m, p, k, reg, note), zlist in per_model_z1.items():
            z_mean, w_std, l_std = _agg_z1(zlist)
            all_rows.append(
                _make_row(
                    cond_name, m, p, k, reg, per_model_n[(m, p, k, reg, note)], z_mean, note,
                    n_boards=len(zlist), within_1db_std=w_std, mean_loss_db_std=l_std,
                )
            )

        # Phase-impairment-adapted SAC (K=12; not zero-shot): trained on ALL 5 boards (seeds 10..14)
        print(f"  [Phase] Training Phase-impairment-adapted SAC (K=12) across {len(PHASE_SEEDS_SAC)} boards...")
        sac_zlist: list[dict[str, float]] = []
        sac_convs: list[float] = []
        for b_i, p_seed in enumerate(PHASE_SEEDS_SAC):
            h_board = apply_phase_impairment(ds.h, sigma_deg, np.random.default_rng(p_seed))
            cl_imp = cluster_users_by_rssi(h_board[ds.train_mask], n_clusters=12, seed=0)
            sac_imp = train_rl_codebook(
                h_board[ds.train_mask], cl_imp, algo="sac", n_bits=4,
                n_steps=1800, fb_noise_std=0.0, seed=0, device="cuda",
            )
            pred_imp = predict_rl_codebook(
                h_board[ds.test_mask], sac_imp.codebook, nv20_src, rng=np.random.default_rng(42 + b_i * 20)
            )
            z_b = compute_z1_metrics(g_te, b_te, achieved_gain_db=pred_imp["achieved_gain_db"])
            sac_zlist.append(z_b)
            conv_pct = float(sac_imp.cluster_gains_true.mean() / sac_imp.oracle_cluster_gains.mean() * 100.0)
            sac_convs.append(conv_pct)
            print(
                f"    board seed={p_seed}: w1db={z_b['within_1db']*100:.1f}%, "
                f"loss={z_b['mean_loss_db']:.2f} dB (conv={conv_pct:.1f}%)"
            )
            del sac_imp
            _clear_cuda()

        z_sac_mean, sac_w_std, sac_l_std = _agg_z1(sac_zlist)
        all_rows.append(
            _make_row(
                cond_name, "SAC 4-bit (K=12, hw-adapted)", "Class-C", 12, "hw-adapted",
                len(h_te), z_sac_mean,
                f"trained on {len(PHASE_SEEDS_SAC)} impaired boards (mean conv={np.mean(sac_convs):.1f}%)",
                n_boards=len(PHASE_SEEDS_SAC), within_1db_std=sac_w_std, mean_loss_db_std=sac_l_std,
            )
        )

    # =========================================================================
    # 3. Cross-BS Shift: O1_28 TX_2 -> RX_1 (opposite side of street, full street)
    # =========================================================================
    print("\n[3/5] CrossBS_TX2 (O1_28 TX_2 -> RX_1, full street stride-4)...")
    tx2 = load_or_build_shift_dataset(
        "TX2_RX1", "o1_28", "TX_2", ("RX_1",), DATA_DIR / "o1_28_tx2_rx1_ula32_1m.npz"
    )
    nv20_tx2 = cell_median_noise_var(tx2.gain_db, 20.0)
    p_ref_tx2 = float(np.median(10.0 ** (np.max(tx2.gain_db, axis=1).astype(np.float64) / 10.0)))
    agc_tx2 = float(np.sqrt(p_ref_src / p_ref_tx2))

    # Deterministic stride-4 spatial sample (~5,097 UEs) spans 100% of street incl. TX_2's own wedge
    idx_tx2 = np.arange(0, len(tx2.los), 4)
    all_rows.extend(
        _eval_spatial_suite(
            "CrossBS_TX2", tx2.h[idx_tx2], tx2.gain_db[idx_tx2], tx2.best[idx_tx2],
            gain_phys_db=tx2.gain_db[idx_tx2], h_phys=tx2.h[idx_tx2],
            noise_var=nv20_tx2, agc_scale=agc_tx2,
            w64=w64, bmw_tree=bmw_tree, crs9=crs9, crs26=crs26, pr_dict=pr_dict,
            rff_lin=rff_lin, dlcb12=dlcb12, dlgf12=dlgf12, rl_cbs=rl_cbs,
            seed=0, include_raw_no_agc=True,
        )
    )
    traj_tx2 = build_axis_trajectories(tx2.pos, seq_len=SEQ_LEN, pred_len=PRED_LEN, speed_ms=10.0, axis="y")
    traj_tx2_sub = traj_tx2[::6]  # 6,660 trajectories evenly covering the entire street
    all_rows.extend(
        _eval_temporal_suite(
            "CrossBS_TX2", tx2.h, tx2.gain_db, tx2.best, tx2.gain_db, traj_tx2_sub,
            noise_var=nv20_tx2, w64=w64, lstm_tr=lstm_tr,
            bpllm_pap=bpllm_pap, bpllm_nopap=bpllm_nopap, seed=0,
        )
    )

    # =========================================================================
    # 4. NLoS Shift: O1_28 TX_3 -> RX_2 + RX_3 (strictly NLoS, E-W trajectories)
    # =========================================================================
    print("\n[4/5] NLoS_RX2_RX3 (O1_28 TX_3 -> RX_2+RX_3, strictly NLoS)...")
    nlos = load_or_build_shift_dataset(
        "TX3_NLOS_RX23", "o1_28", "TX_3", ("RX_2", "RX_3"),
        DATA_DIR / "o1_28_tx3_nlos_rx23_ula32_1m.npz", los_filter=0,
    )
    nv20_nlos = cell_median_noise_var(nlos.gain_db, 20.0)
    p_ref_nlos = float(np.median(10.0 ** (np.max(nlos.gain_db, axis=1).astype(np.float64) / 10.0)))
    agc_nlos = float(np.sqrt(p_ref_src / p_ref_nlos))

    all_rows.extend(
        _eval_spatial_suite(
            "NLoS_RX2_RX3", nlos.h, nlos.gain_db, nlos.best,
            gain_phys_db=nlos.gain_db, h_phys=nlos.h,
            noise_var=nv20_nlos, agc_scale=agc_nlos,
            w64=w64, bmw_tree=bmw_tree, crs9=crs9, crs26=crs26, pr_dict=pr_dict,
            rff_lin=rff_lin, dlcb12=dlcb12, dlgf12=dlgf12, rl_cbs=rl_cbs,
            seed=0, include_raw_no_agc=True,
        )
    )
    traj_nlos = build_axis_trajectories(nlos.pos, seq_len=SEQ_LEN, pred_len=PRED_LEN, speed_ms=10.0, axis="x")
    all_rows.extend(
        _eval_temporal_suite(
            "NLoS_RX2_RX3", nlos.h, nlos.gain_db, nlos.best, nlos.gain_db, traj_nlos,
            noise_var=nv20_nlos, w64=w64, lstm_tr=lstm_tr,
            bpllm_pap=bpllm_pap, bpllm_nopap=bpllm_nopap, seed=0,
        )
    )

    # =========================================================================
    # 5. Cross-Frequency Shift: O1_60 (60 GHz!) TX_3 -> RX_1 (tile-disjoint test!)
    # =========================================================================
    print("\n[5/5] CrossFreq_O1_60 (O1_60 60 GHz TX_3 -> RX_1, tile-disjoint test split)...")
    o1_60 = load_or_build_shift_dataset(
        "O1_60_TX3_RX1", "o1_60", "TX_3", ("RX_1",),
        DATA_DIR / "o1_60_tx3_rx1_ula32_1m.npz",
    )
    # Apply EXACT same 30x30 m spatial tile split so zero spatial overlap with O1_28 train tiles
    from telecom.dataset import tile_split

    sp60 = tile_split(o1_60.pos, tile_m=30.0, seed=0)
    te60 = sp60 == "test"
    nv20_60 = cell_median_noise_var(o1_60.gain_db[sp60 == "train"], 20.0)
    p_ref_60 = float(np.median(10.0 ** (np.max(o1_60.gain_db[sp60 == "train"], axis=1).astype(np.float64) / 10.0)))
    agc_60 = float(np.sqrt(p_ref_src / p_ref_60))

    all_rows.extend(
        _eval_spatial_suite(
            "CrossFreq_O1_60", o1_60.h[te60], o1_60.gain_db[te60], o1_60.best[te60],
            gain_phys_db=o1_60.gain_db[te60], h_phys=o1_60.h[te60],
            noise_var=nv20_60, agc_scale=agc_60,
            w64=w64, bmw_tree=bmw_tree, crs9=crs9, crs26=crs26, pr_dict=pr_dict,
            rff_lin=rff_lin, dlcb12=dlcb12, dlgf12=dlgf12, rl_cbs=rl_cbs,
            seed=0, include_raw_no_agc=True,
        )
    )
    traj_60 = build_axis_trajectories(o1_60.pos, mask=te60, seq_len=SEQ_LEN, pred_len=PRED_LEN, speed_ms=10.0, axis="y")
    all_rows.extend(
        _eval_temporal_suite(
            "CrossFreq_O1_60", o1_60.h, o1_60.gain_db, o1_60.best, o1_60.gain_db, traj_60,
            noise_var=nv20_60, w64=w64, lstm_tr=lstm_tr,
            bpllm_pap=bpllm_pap, bpllm_nopap=bpllm_nopap, seed=0,
        )
    )

    df = pd.DataFrame(all_rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    pd.set_option("display.max_columns", 16)
    pd.set_option("display.width", 230)
    piv_w = df.pivot_table(index=["paradigm", "model", "pilots_k"], columns="condition", values="within_1db") * 100.0
    piv_l = df.pivot_table(index=["paradigm", "model", "pilots_k"], columns="condition", values="mean_loss_db")
    order = ["Clean_TX3_RX1", "Phase_15deg", "Phase_30deg", "CrossBS_TX2", "NLoS_RX2_RX3", "CrossFreq_O1_60"]
    print("\n=== Stage 7A Degradation Matrix: Within <= 1 dB (%) ===")
    print(piv_w[[c for c in order if c in piv_w.columns]].round(1).to_string())
    print("\n=== Stage 7A Degradation Matrix: Mean Beamforming Loss (dB) ===")
    print(piv_l[[c for c in order if c in piv_l.columns]].round(2).to_string())
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
