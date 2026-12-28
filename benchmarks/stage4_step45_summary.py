"""Reproducible Stage 4 Finale (Step 4.5): unified Class A+B table & 2 final figures.

Outputs:
  - results/stage4_class_b_summary.csv        (unified multi-criteria table + Pareto status)
  - results/stage4_step45_artifacts.npz       (learned DLCB W_probe + SNR=20dB test losses for CDF)
  - results/stage4_class_b_curves.png         (SNR curves + 20 dB & 10 dB Pareto slices)
  - results/stage4_beam_patterns_and_cdf.png  (learned DLCB probes vs fixed DFT + loss CDF)

Run from repo root:
    .venv/bin/python benchmarks/stage4_step45_summary.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
        "figure.titleweight": "bold",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "grid.linestyle": "--",
        "grid.alpha": 0.28,
    }
)

from telecom import build_dft_codebook, load_benchmark_data
from telecom.class_a import PROBES_8, noisy_exhaustive_search
from telecom.class_b import probe_features
from telecom.dlgf_models import fit_dlcb, fit_dlgf, predict_dlcb_cuda, predict_dlgf_cuda
from telecom.pilots import cell_median_noise_var, measure_pilots
from telecom.rff_cc import fit_rff_classifier, predict_rff_topk

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SNR_ORDER = ["SNR=inf", "SNR=20dB", "SNR=10dB", "SNR=0dB"]
SNR_LABELS = ["Noiseless", "20 dB", "10 dB", "0 dB"]


def _pareto_mask(ks: np.ndarray, losses: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated points (minimizing both K and mean_loss_db)."""
    n = len(ks)
    is_nd = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and ks[j] <= ks[i] and losses[j] <= losses[i] and (
                ks[j] < ks[i] or losses[j] < losses[i]
            ):
                is_nd[i] = False
                break
    return is_nd


def build_summary_table(
    df_a: pd.DataFrame,
    df_41: pd.DataFrame,
    df_42: pd.DataFrame,
    df_43: pd.DataFrame,
    df_44: pd.DataFrame,
    egc_mean_db: float,
) -> pd.DataFrame:
    """Build compact unified Class A + Class B summary table with Pareto flags."""
    df_static = pd.concat([df_a, df_41, df_42, df_43], ignore_index=True)

    specs = [
        ("Class-A", "Noisy Exhaustive DFT-64", "Full 64 DFT pilots", 64),
        ("Class-A", "Greedy CRS (d=0.05, K=26)", "26 calibrated DFT pilots", 26),
        ("Class-A", "Greedy CRS (d=0.20, K=9)", "9 calibrated DFT pilots", 9),
        ("Class-A", "Hier BMW-SS (PA-limited)", "2-branch wide-beam tree", 12),
        ("Class-A", "8 Probes + 7 Local (waveweaver)", "8 DFT + 7 local neighbors", 15),
        ("Class-B", "1-NN (pos)", "2D GPS coords (no pilots)", 0),
        ("Class-B", "MLP 128-128 (pos)", "2D GPS coords (no pilots)", 0),
        ("Class-B", "RFF-MLP (pos)", "2D GPS + RFF (no pilots)", 0),
        ("Class-B", "MLP (8 probes + top-3)", "8 fixed DFT (clean train) + 3", 11),
        ("Class-B", "CC-ISOMAP + RFF-MLP (8 probes)", "8 fixed DFT -> 2D ISOMAP", 8),
        ("Class-B", "RFF-Linear (8 probes, train 20dB)", "8 fixed DFT (train 20dB)", 8),
        ("Class-B", "DLCB (K=8, train 20dB)", "8 learned analog probes", 8),
        ("Class-B", "DLCB (K=12, train 20dB)", "12 learned analog probes", 12),
        ("Class-B", "DLGF (K=12, train 20dB)", "12 learned probes -> grid-free", 12),
    ]

    summary_rows = []
    for cls_lbl, model_name, inp_desc, k_val in specs:
        sub = df_static[df_static["model"] == model_name].set_index("condition")
        w_inf = float(sub.loc["SNR=inf", "within_1db"]) * 100.0 if "SNR=inf" in sub.index else np.nan
        w_20 = float(sub.loc["SNR=20dB", "within_1db"]) * 100.0 if "SNR=20dB" in sub.index else w_inf
        w_10 = float(sub.loc["SNR=10dB", "within_1db"]) * 100.0 if "SNR=10dB" in sub.index else w_inf
        w_0 = float(sub.loc["SNR=0dB", "within_1db"]) * 100.0 if "SNR=0dB" in sub.index else w_inf
        ref_cond = "SNR=20dB" if "SNR=20dB" in sub.index else "SNR=inf"
        loss_20 = float(sub.loc[ref_cond, "mean_loss_db"])
        loss_10 = float(sub.loc["SNR=10dB", "mean_loss_db"]) if "SNR=10dB" in sub.index else loss_20
        gap_egc_db = egc_mean_db - float(sub.loc[ref_cond, "mean_gain_db"])
        egc_pct = float(100.0 * (10.0 ** (-gap_egc_db / 10.0)))
        summary_rows.append(
            {
                "class": cls_lbl,
                "model": model_name,
                "input_assumption": inp_desc,
                "pilots_k": k_val,
                "w1db_inf_pct": round(w_inf, 1),
                "w1db_20db_pct": round(w_20, 1),
                "w1db_10db_pct": round(w_10, 1),
                "w1db_0db_pct": round(w_0, 1),
                "loss_20db_db": round(loss_20, 3),
                "loss_10db_db": round(loss_10, 3),
                "egc_pct_at_20db": round(egc_pct, 1),
                "latency_us": round(float(sub.loc[ref_cond, "latency_us_per_user"]), 3),
                "vram_mb": round(float(sub.loc[ref_cond, "peak_vram_mb"]), 1),
                "n_params": int(sub.loc[ref_cond, "n_params"]),
            }
        )

    # Append temporal LSTM (v=10 m/s, h=1) clearly marked as temporal-history regime
    sub_l = df_44[df_44["model"] == "LSTM 2x128 (h=1, train v10/20dB)"].set_index("condition")
    summary_rows.append(
        {
            "class": "Class-B (Temp)",
            "model": "LSTM 2x128 (h=1, v=10 m/s)",
            "input_assumption": "8 past noisy slots (0 future K)",
            "pilots_k": 0,
            "w1db_inf_pct": round(float(sub_l.loc["v10_SNR=inf", "within_1db"]) * 100.0, 1),
            "w1db_20db_pct": round(float(sub_l.loc["v10_SNR=20dB", "within_1db"]) * 100.0, 1),
            "w1db_10db_pct": round(float(sub_l.loc["v10_SNR=10dB", "within_1db"]) * 100.0, 1),
            "w1db_0db_pct": round(float(sub_l.loc["v10_SNR=0dB", "within_1db"]) * 100.0, 1),
            "loss_20db_db": round(float(sub_l.loc["v10_SNR=20dB", "mean_loss_db"]), 3),
            "loss_10db_db": round(float(sub_l.loc["v10_SNR=10dB", "mean_loss_db"]), 3),
            "egc_pct_at_20db": np.nan,
            "latency_us": round(float(sub_l.loc["v10_SNR=20dB", "latency_us_per_user"]), 3),
            "vram_mb": round(float(sub_l.loc["v10_SNR=20dB", "peak_vram_mb"]), 1),
            "n_params": int(sub_l.loc["v10_SNR=20dB", "n_params"]),
        }
    )

    out = pd.DataFrame(summary_rows)
    # Pareto status strictly among pilot-probing models (K > 0, no GPS oracle)
    probe_m = out["pilots_k"] > 0
    nd20 = _pareto_mask(out.loc[probe_m, "pilots_k"].to_numpy(), out.loc[probe_m, "loss_20db_db"].to_numpy())
    nd10 = _pareto_mask(out.loc[probe_m, "pilots_k"].to_numpy(), out.loc[probe_m, "loss_10db_db"].to_numpy())
    status = np.full(len(out), "Zero-pilot / side-info", dtype=object)
    p_idx = np.flatnonzero(probe_m)
    for loc_i, glob_i in enumerate(p_idx):
        if nd20[loc_i] and nd10[loc_i]:
            status[glob_i] = "Pareto (20 & 10 dB)"
        elif nd20[loc_i]:
            status[glob_i] = "Pareto (20 dB)"
        elif nd10[loc_i]:
            status[glob_i] = "Pareto (10 dB)"
        else:
            status[glob_i] = "Dominated"
    out["pareto_status"] = status
    return out


def compute_and_save_artifacts() -> dict[str, np.ndarray]:
    """Extract learned DLCB-12 probing codebook & SNR=20 dB per-user losses for CDF + patterns."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5060 Ti required for Step 4.5 artifact generation.")

    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    tr, cal, te = ds.train_mask, ds.cal_mask, ds.test_mask
    nv20 = cell_median_noise_var(ds.gain_db[tr], 20.0)
    h_te, g_te = ds.h[te], ds.gain_db[te]
    ideal = g_te.max(axis=1)
    idx = np.arange(len(h_te))

    # Reuse cached Class A losses + train deterministic K=12 DLCB/DLGF & RFF-Linear (8 probes)
    l3 = dict(np.load(RES / "stage3_losses_20db.npz"))
    exh_out = noisy_exhaustive_search(h_te, w64, nv20, rng=np.random.default_rng(0))
    loss_exh = (ideal - g_te[idx, exh_out["chosen"]]).astype(np.float32)

    cb12 = fit_dlcb(
        ds.h[tr], ds.best[tr], ds.h[cal], ds.best[cal],
        delta_train=ds.delta_train, train_noise_var=nv20, n_probes=12, seed=0, device="cuda",
    )
    gf12 = fit_dlgf(
        ds.h[tr], ds.h[cal],
        delta_train=ds.delta_train, train_noise_var=nv20, n_probes=12, seed=0, device="cuda",
    )
    h_gpu = torch.from_numpy((h_te / ds.delta_train).astype(np.complex64)).cuda()
    loss_cb12 = (ideal - g_te[idx, predict_dlcb_cuda(cb12, h_gpu, nv20, seed=0)["chosen"]]).astype(np.float32)
    loss_gf12 = (ideal - predict_dlgf_cuda(gf12, h_te, h_gpu, nv20, seed=0)["achieved_gain_db"]).astype(np.float32)
    w_dlcb12 = cb12.model.prober.probing_codebook().detach().cpu().numpy().astype(np.complex64)

    x_tr_p = probe_features(measure_pilots(ds.h[tr], w64[PROBES_8], nv20, rng=np.random.default_rng(42)))
    x_ca_p = probe_features(measure_pilots(ds.h[cal], w64[PROBES_8], nv20, rng=np.random.default_rng(43)))
    x_te_p = probe_features(measure_pilots(h_te, w64[PROBES_8], nv20, rng=np.random.default_rng(0)))
    rff8 = fit_rff_classifier(
        x_tr_p, ds.best[tr], x_ca_p, ds.best[cal],
        kind="linear", n_rff=256, sigma_grid=(0.1,), seed=0, device="cuda",
    )
    loss_rff8 = (ideal - g_te[idx, predict_rff_topk(rff8, x_te_p)["chosen"]]).astype(np.float32)

    egc_db = (10.0 * np.log10((np.sum(np.abs(h_te), axis=1) ** 2) / 32.0 + 1e-30)).astype(np.float32)
    artifacts = {
        "w_dlcb12": w_dlcb12,
        "w_fixed8": w64[PROBES_8].astype(np.complex64),
        "loss_exh": loss_exh,
        "loss_bmw12": l3["bmw_k12"],
        "loss_crs26": l3["crs_k26"],
        "loss_rff8": loss_rff8,
        "loss_cb12": loss_cb12,
        "loss_gf12": loss_gf12,
        "egc_mean_db": np.array([float(egc_db.mean())], dtype=np.float32),
    }
    np.savez_compressed(RES / "stage4_step45_artifacts.npz", **artifacts)
    return artifacts


def plot_class_b_finale_curves(
    df_a: pd.DataFrame,
    df_41: pd.DataFrame,
    df_42: pd.DataFrame,
    df_43: pd.DataFrame,
    df_44: pd.DataFrame,
    save_path: Path,
) -> None:
    """3-panel finale: SNR degradation (+ majority prior & LSTM) + clean 20 dB & 10 dB Pareto."""
    df_all = pd.concat([df_a, df_41, df_42, df_43], ignore_index=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9))

    series = [
        ("Noisy Exhaustive DFT-64", "A: Exhaustive (64)", "k--o", 1.5),
        ("Greedy CRS (d=0.20, K=9)", "A: Greedy CRS (9)", "C2--^", 1.5),
        ("DLCB (K=12, train 20dB)", "B: DLCB (12, 20dB)", "C0-s", 2.2),
        ("DLGF (K=12, train 20dB)", "B: DLGF (12, 20dB)", "C1-P", 1.9),
        ("RFF-Linear (8 probes, train 20dB)", "B: RFF-Lin (8, 20dB)", "C5-d", 1.6),
        ("MLP (8 probes + top-3)", "B: MLP 8+3 (11, clean)", "C4:v", 1.5),
    ]
    for m, lbl, sty, lw in series:
        s = df_all[df_all["model"] == m].set_index("condition").loc[SNR_ORDER]
        ax1.plot(range(4), s["within_1db"].values * 100.0, sty, lw=lw, ms=5.2, label=lbl)

    # Add BeamLSTM h=4 (4-step horizon x 100 ms, K=0 future pilots; unified with Stages 6-7)
    sub_l = df_44[df_44["model"] == "LSTM 2x128 (h=4, train v10/20dB)"].set_index("condition")
    l_vals = [float(sub_l.loc[f"v10_{c}", "within_1db"]) * 100.0 for c in SNR_ORDER]
    ax1.plot(range(4), l_vals, "C3-.", marker="x", lw=1.7, ms=6, label="B: BeamLSTM h=4 (K=0)")
    ax1.axhline(44.2, color="#6b7280", ls=":", lw=1.2, label="Prior #63 (K=0, 44.2%)")

    ax1.set_xticks(range(4), SNR_LABELS)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Users within <= 1 dB of ideal DFT-64 (%)")
    ax1.set_xlabel("Cell-median post-BF SNR")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7.2, loc="lower left")
    ax1.set_title("Class B (Full) vs Class A Across SNR", fontsize=10.5)

    keep = [
        "Noisy Exhaustive DFT-64",
        "Greedy CRS (d=0.05, K=26)",
        "Greedy CRS (d=0.20, K=9)",
        "Hier BMW-SS (PA-limited)",
        "RFF-Linear (8 probes, train 20dB)",
        "CC-ISOMAP + RFF-MLP (8 probes)",
        "MLP (8 probes + top-3)",
        "DLCB (K=8, train 20dB)",
        "DLCB (K=12, train 20dB)",
        "DLGF (K=12, train 20dB)",
    ]
    short = {
        "Noisy Exhaustive DFT-64": "Exh (64)",
        "Greedy CRS (d=0.05, K=26)": "CRS (26)",
        "Greedy CRS (d=0.20, K=9)": "CRS (9)",
        "Hier BMW-SS (PA-limited)": "BMW-SS (12)",
        "RFF-Linear (8 probes, train 20dB)": "RFF-Lin (8)",
        "CC-ISOMAP + RFF-MLP (8 probes)": "CC-ISO (8)",
        "MLP (8 probes + top-3)": "MLP 8+3 (11)",
        "DLCB (K=8, train 20dB)": "DLCB (8)",
        "DLCB (K=12, train 20dB)": "DLCB (12)",
        "DLGF (K=12, train 20dB)": "DLGF (12)",
    }
    off_20 = {
        "Exh (64)": (-44, 7), "CRS (26)": (6, 2), "CRS (9)": (6, 3), "BMW-SS (12)": (7, -10),
        "RFF-Lin (8)": (6, -11), "CC-ISO (8)": (6, 3), "MLP 8+3 (11)": (-36, 7),
        "DLCB (8)": (6, 4), "DLCB (12)": (7, -3), "DLGF (12)": (7, -3),
    }
    off_10 = {
        "Exh (64)": (-44, 7), "CRS (26)": (6, 3), "CRS (9)": (-14, -14), "BMW-SS (12)": (7, -3),
        "RFF-Lin (8)": (6, 4), "CC-ISO (8)": (6, 3), "MLP 8+3 (11)": (-58, -10),
        "DLCB (8)": (6, 2), "DLCB (12)": (7, 3), "DLGF (12)": (7, -10),
    }

    for ax, cond, offs, ylim, ttl in [
        (ax2, "SNR=20dB", off_20, (0, 11.8), "Pareto Slice at SNR = 20 dB (in-dist)"),
        (ax3, "SNR=10dB", off_10, (5.5, 19.5), "Pareto Slice at SNR = 10 dB (OOD -10 dB)"),
    ]:
        sub = df_all[(df_all["condition"] == cond) & (df_all["model"].isin(keep))].sort_values(
            ["pilots_k", "mean_loss_db"]
        )
        for par, col, mk in (("Class-A", "#d97706", "s"), ("Class-B", "#2563eb", "o")):
            p = sub[sub["paradigm"] == par]
            ax.scatter(p["pilots_k"], p["mean_loss_db"], c=col, marker=mk, s=55, zorder=4, label=par)
        fk, fl, best_l = [], [], np.inf
        for _, r in sub.iterrows():
            if r["mean_loss_db"] < best_l - 1e-6:
                best_l = float(r["mean_loss_db"])
                fk.append(float(r["pilots_k"]))
                fl.append(best_l)
            lbl = short[r["model"]]
            ax.annotate(
                lbl, (r["pilots_k"], r["mean_loss_db"]),
                xytext=offs[lbl], textcoords="offset points", fontsize=7.6, color="#111827",
            )
        ax.plot(fk, fl, "--", c="#111827", lw=1.4, alpha=0.75, label="Pareto front")
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 9, 11, 12, 26, 64], ["8", "9", "11", "12", "26", "64"])
        ax.set_xlim(7.2, 74)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.6, loc="upper right")
        ax.set_xlabel("Pilot budget K per user (log2)")
        ax.set_title(ttl, fontsize=10.5)

    ax2.set_ylabel("Mean beamforming loss vs ideal DFT-64 (dB)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_beam_patterns_and_cdf(art: dict[str, np.ndarray], save_path: Path) -> None:
    """Two-panel physical diagnosis: learned DLCB probing patterns vs DFT + SNR=20 dB loss CDF."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))

    # Left: Probing codebook spatial envelope max_k |w_k^H a(u)|^2 (dB)
    u = np.linspace(-1.0, 1.0, 1201)
    n_ant = art["w_dlcb12"].shape[1]
    a_mat = np.exp(1j * np.pi * np.outer(np.arange(n_ant), u)) / np.sqrt(n_ant)

    p_fixed = 10.0 * np.log10(np.abs(art["w_fixed8"].conj() @ a_mat) ** 2 + 1e-12)
    p_dlcb = 10.0 * np.log10(np.abs(art["w_dlcb12"].conj() @ a_mat) ** 2 + 1e-12)

    for k in range(len(p_dlcb)):
        ax1.plot(u, p_dlcb[k], color="#2563eb", lw=0.65, alpha=0.22)
    ax1.plot(u, p_fixed.max(axis=0), color="#dc2626", ls="--", lw=1.6, label="Fixed 8 DFT probes (max env.)")
    ax1.plot(u, p_dlcb.max(axis=0), color="#1d4ed8", lw=2.1, label="Learned DLCB 12 probes (max env.)")
    ax1.axhline(-13.0, color="#6b7280", ls=":", lw=0.9, alpha=0.7)
    ax1.set_ylim(-28, 2)
    ax1.set_xlim(-1.0, 1.0)
    ax1.set_xlabel("Spatial frequency u = sin(phi)")
    ax1.set_ylabel("Probing gain rel. to pencil beam (dB)")
    ax1.set_title("Learned DLCB-12 Probes vs Fixed 8 DFT Probes")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.2, loc="lower center")

    # Right: Empirical CDF of beamforming gain loss at SNR=20 dB (test, n=4242)
    cdf_series = [
        (art["loss_cb12"], "DLCB (K=12, 20dB)", "#2563eb", "-", 2.2),
        (art["loss_exh"], "Exhaustive DFT-64 (K=64)", "#111827", "--", 1.7),
        (art["loss_gf12"], "DLGF (K=12, grid-free)", "#ea580c", "-", 2.0),
        (art["loss_crs26"], "Greedy CRS (K=26)", "#16a34a", "-.", 1.7),
        (art["loss_bmw12"], "Hier BMW-SS (K=12)", "#6b7280", ":", 1.7),
        (art["loss_rff8"], "RFF-Linear (K=8, fixed)", "#9333ea", "--", 1.5),
    ]
    for lv, lbl, col, ls, lw in cdf_series:
        s = np.sort(lv)
        y_cdf = np.linspace(0.0, 100.0, len(s))
        ax2.plot(s, y_cdf, color=col, ls=ls, lw=lw, label=lbl)

    ax2.axvline(0.0, color="#2563eb", ls=":", lw=1.0, alpha=0.6)
    ax2.axvline(1.0, color="#111827", ls=":", lw=1.0, alpha=0.7)
    ax2.axhline(90.0, color="#dc2626", ls=":", lw=0.9, alpha=0.65)
    ax2.text(17.5, 91.5, "CDF90", fontsize=8, color="#dc2626")
    ax2.text(1.3, 8, "1 dB", fontsize=8, color="#111827")
    ax2.set_xlim(-1.0, 22.0)
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("Beamforming loss vs ideal DFT-64 at SNR=20 dB (dB)")
    ax2.set_ylabel("Cumulative share of test users (%)")
    ax2.set_title("Gain-Loss CDF at SNR = 20 dB (tail & super-DFT <0 dB)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.8, loc="lower right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    df_a = pd.read_csv(RES / "stage3_class_a_all.csv")
    df_41 = pd.read_csv(RES / "stage4_step41.csv")
    df_42 = pd.read_csv(RES / "stage4_step42_dlgf.csv")
    df_43 = pd.read_csv(RES / "stage4_step43_rff_cc.csv")
    df_44 = pd.read_csv(RES / "stage4_step44_lstm.csv")

    art = compute_and_save_artifacts()
    summary = build_summary_table(
        df_a, df_41, df_42, df_43, df_44, egc_mean_db=float(art["egc_mean_db"][0])
    )
    summary.to_csv(RES / "stage4_class_b_summary.csv", index=False)

    plot_class_b_finale_curves(df_a, df_41, df_42, df_43, df_44, RES / "stage4_class_b_curves.png")
    plot_beam_patterns_and_cdf(art, RES / "stage4_beam_patterns_and_cdf.png")

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 240)
    print(summary.to_string(index=False))
    print(f"\nSaved: {RES / 'stage4_class_b_summary.csv'}")
    print(f"Saved: {RES / 'stage4_class_b_curves.png'}")
    print(f"Saved: {RES / 'stage4_beam_patterns_and_cdf.png'}")


if __name__ == "__main__":
    main()
