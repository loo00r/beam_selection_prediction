"""Generate Stage 7 publication figures:
  1. results/stage7_degradation_heatmap.png — Level B Shared Zero-Shot Degradation Matrix
  2. results/stage7_pareto_4paradigms.png    — Unified 4-Paradigm Pareto Fronts (K & N=1 Latency)

Run from repo root:
    MPLCONFIGDIR=/tmp/mpl MPLBACKEND=Agg .venv/bin/python benchmarks/stage7_plots.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DEG_CSV = RES / "stage7_degradation_matrix.csv"
PAR_CSV = RES / "stage7_pareto_master.csv"
FIG_DEG = RES / "stage7_degradation_heatmap.png"
FIG_PAR = RES / "stage7_pareto_4paradigms.png"

PARADIGM_STYLE = {
    "Class-A": ("#333333", "o", "Class A: Non-ML / Stat"),
    "Class-B": ("#1f77b4", "s", "Class B: Classical ML / DL"),
    "Class-C": ("#2ca02c", "^", "Class C: RL / Bandits"),
    "Class-D": ("#d62728", "D", "Class D: LLM (BP-LLM)"),
}


def plot_degradation(df: pd.DataFrame) -> None:
    conds = [
        ("Clean_TX3_RX1", "Clean Ref\nTX_3 RX_1"),
        ("Phase_15deg", "RF Phase\n±15°"),
        ("Phase_30deg", "RF Phase\n±30°"),
        ("CrossBS_TX2", "Cross-BS\nTX_2 RX_1"),
        ("NLoS_RX2_RX3", "Unseen NLoS\nRX_2 + RX_3"),
        ("CrossFreq_O1_60", "Cross-Freq\nO1_60 (60GHz)"),
    ]
    cond_keys = [c[0] for c in conds]
    cond_labels = [c[1] for c in conds]

    model_order = [
        ("Class-A", "Exhaustive DFT-64", "A: Exhaustive DFT-64 (K=64)"),
        ("Class-A", "Greedy CRS (K=26)", "A: Greedy CRS (K=26)"),
        ("Class-A", "Greedy CRS (K=9)", "A: Greedy CRS (K=9)"),
        ("Class-A", "BMW-SS Hier (K=12)", "A: BMW-SS Hier (K=12)"),
        ("Class-A", "Last-Beam Hold (h=4)", "A: Last-Beam Hold (K=0, h=4)"),
        ("Class-B", "DLCB (K=12)", "B: DLCB (K=12, +AGC)"),
        ("Class-B", "DLCB (K=12, no-AGC)", "B: DLCB (K=12, no-AGC)"),
        ("Class-B", "DLGF (K=12)", "B: DLGF (K=12, +AGC)"),
        ("Class-B", "RFF-Linear (K=8)", "B: RFF-Linear (K=8, rel-dB)"),
        ("Class-B", "BeamLSTM (h=4)", "B: BeamLSTM (K=0, h=4)"),
        ("Class-C", "PR-Greedy BAI (K=26)", "C: PR-Greedy BAI (K=26, 0-train)"),
        ("Class-C", "PR-Greedy BAI (K=12)", "C: PR-Greedy BAI (K=12, 0-train)"),
        ("Class-C", "DDPG 4-bit (K=12)", "C: DDPG 4-bit (K=12)"),
        ("Class-C", "SAC 4-bit (K=12)", "C: SAC 4-bit (K=12, zero-shot)"),
        ("Class-C", "SAC 4-bit (K=12, hw-adapted)", "C: SAC 4-bit (K=12, hw-adapted*)"),
        ("Class-D", "BP-LLM (+PaP, h=4)", "D: BP-LLM (+PaP, K=0, h=4)"),
        ("Class-D", "BP-LLM (w/o PaP, h=4)", "D: BP-LLM (w/o PaP, K=0, h=4)"),
    ]

    piv = df.pivot_table(index="model", columns="condition", values="within_1db") * 100.0
    mat = np.full((len(model_order), len(cond_keys)), np.nan)
    for i, (_, mkey, _) in enumerate(model_order):
        for j, ckey in enumerate(cond_keys):
            if mkey in piv.index and ckey in piv.columns:
                mat[i, j] = piv.loc[mkey, ckey]

    fig, (ax_hm, ax_bar) = plt.subplots(
        1, 2, figsize=(16.5, 7.6), dpi=150, gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad("#ececec")
    im = ax_hm.imshow(mat, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                ax_hm.text(j, i, "—", ha="center", va="center", color="#888888", fontsize=8.5)
            else:
                txt_col = "white" if (v < 28 or v > 84) else "#111111"
                ax_hm.text(j, i, f"{v:.1f}%", ha="center", va="center", color=txt_col, fontsize=8.0, fontweight="bold")

    # Paradigm divider lines
    for y_sep in (4.5, 9.5, 14.5):
        ax_hm.axhline(y_sep, color="#222222", lw=1.4)

    ax_hm.set_xticks(np.arange(len(cond_keys)))
    ax_hm.set_xticklabels(cond_labels, fontsize=8.6, fontweight="bold")
    ax_hm.set_yticks(np.arange(len(model_order)))
    ax_hm.set_yticklabels([x[2] for x in model_order], fontsize=8.5)
    ax_hm.set_title("A. Shared Degradation Matrix: Within <= 1 dB (%) at Local SNR = 20 dB", fontsize=10.8, fontweight="bold", pad=10)
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.032, pad=0.02)
    cbar.set_label("Users within <= 1 dB of ideal DFT-64 (%)", fontsize=8.5)

    # Panel B: 3 Critical Failure Boundaries (horizontal grouped bars)
    ax_bar.set_title("B. Key Applicability Boundaries (Break vs Survive)", fontsize=10.6, fontweight="bold", pad=10)
    spot_rows = [
        # Severe phase error ±30°
        ("±30°: SAC hw-adapted* (K=12)", float(piv.loc["SAC 4-bit (K=12, hw-adapted)", "Phase_30deg"]), "#2ca02c"),
        ("±30°: DLGF grid-free (K=12)", float(piv.loc["DLGF (K=12)", "Phase_30deg"]), "#1f77b4"),
        ("±30°: Exhaustive DFT-64", float(piv.loc["Exhaustive DFT-64", "Phase_30deg"]), "#555555"),
        ("±30°: DLCB zero-shot (K=12)", float(piv.loc["DLCB (K=12)", "Phase_30deg"]), "#6baed6"),
        # Unseen NLoS (RX_2+RX_3)
        ("NLoS: Exhaustive DFT-64", float(piv.loc["Exhaustive DFT-64", "NLoS_RX2_RX3"]), "#555555"),
        ("NLoS: PR-Greedy BAI (K=26)", float(piv.loc["PR-Greedy BAI (K=26)", "NLoS_RX2_RX3"]), "#2ca02c"),
        ("NLoS: BMW-SS Hier (K=12)", float(piv.loc["BMW-SS Hier (K=12)", "NLoS_RX2_RX3"]), "#7f7f7f"),
        ("NLoS: DLCB (K=12, +AGC)", float(piv.loc["DLCB (K=12)", "NLoS_RX2_RX3"]), "#1f77b4"),
        ("NLoS: BeamLSTM (K=0, h=4)", float(piv.loc["BeamLSTM (h=4)", "NLoS_RX2_RX3"]), "#6baed6"),
        ("NLoS: BP-LLM (+PaP, K=0)", float(piv.loc["BP-LLM (+PaP, h=4)", "NLoS_RX2_RX3"]), "#d62728"),
        ("NLoS: SAC 4-bit (K=12)", float(piv.loc["SAC 4-bit (K=12)", "NLoS_RX2_RX3"]), "#74c476"),
        ("NLoS: DLCB (K=12, no-AGC)", float(piv.loc["DLCB (K=12, no-AGC)", "NLoS_RX2_RX3"]), "#aec7e8"),
        # Cross-BS TX_2 & Cross-Freq O1_60: LSTM vs BP-LLM
        ("TX_2: BeamLSTM (K=0, h=4)", float(piv.loc["BeamLSTM (h=4)", "CrossBS_TX2"]), "#1f77b4"),
        ("TX_2: BP-LLM (+PaP, K=0)", float(piv.loc["BP-LLM (+PaP, h=4)", "CrossBS_TX2"]), "#d62728"),
        ("O1_60: BeamLSTM (K=0, h=4)", float(piv.loc["BeamLSTM (h=4)", "CrossFreq_O1_60"]), "#1f77b4"),
        ("O1_60: BP-LLM (+PaP, K=0)", float(piv.loc["BP-LLM (+PaP, h=4)", "CrossFreq_O1_60"]), "#d62728"),
    ]
    y_pos = np.arange(len(spot_rows))
    vals = [r[1] for r in spot_rows]
    cols = [r[2] for r in spot_rows]
    labels = [r[0] for r in spot_rows]

    ax_bar.barh(y_pos, vals, color=cols, alpha=0.88, height=0.72)
    for y, v in zip(y_pos, vals, strict=True):
        ax_bar.text(v + 1.2, y, f"{v:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold")

    # Genie DFT-64 impaired line for ±30° block (rows 0..3)
    genie_30 = float(piv.loc["Genie DFT-64 (impaired)", "Phase_30deg"])
    ax_bar.plot([genie_30, genie_30], [-0.5, 3.5], color="#000000", ls="--", lw=1.5)
    ax_bar.text(
        genie_30 + 3.0, 2.85, f"Genie DFT ±30° ({genie_30:.1f}%)",
        fontsize=7.3, color="#111111", bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#888888", "alpha": 0.9},
    )

    for sep in (3.5, 11.5):
        ax_bar.axhline(sep, color="#444444", ls=":", lw=1.1)

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=8.2)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 96)
    ax_bar.set_xlabel("Within <= 1 dB of ideal DFT-64 (%)")
    ax_bar.grid(axis="x", alpha=0.3)

    fig.suptitle(
        "Stage 7A (Level B): Zero-Shot Degradation Matrix Across All 4 Paradigms (Trained Once on O1_28 TX_3 -> RX_1, 20 dB)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.008,
        "*SAC hw-adapted is trained directly on the unknown impaired RF array via scalar RSSI (Zhang 2021 / arXiv:2603.19930); all other rows are strictly zero-shot.",
        ha="center",
        fontsize=8.2,
        style="italic",
        color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.025, 1.0, 0.96))
    fig.savefig(FIG_DEG, dpi=150)
    plt.close(fig)
    print(f"Saved: {FIG_DEG}")


def plot_pareto(df: pd.DataFrame) -> None:
    # Exclude GPS side-info from radio/temporal Pareto plots (kept in CSV table as side-info control)
    sub = df[~df["input_type"].str.contains("GPS")].copy()

    fig, (ax_k, ax_lat) = plt.subplots(1, 2, figsize=(16.5, 6.4), dpi=150)

    # =========================================================================
    # Panel A: Mean Beamforming Loss (dB) vs Pilot Budget K (SNR = 20 dB & 10 dB)
    # =========================================================================
    # Map K=0 to x=2 on symlog-like visual spacing so K=0..64 reads cleanly
    k_ticks = [0, 8, 9, 12, 15, 26, 64]
    k_pos_map = {0: 0.0, 8: 2.0, 9: 2.45, 12: 3.2, 15: 3.85, 26: 4.85, 64: 6.2}

    # Plot 20 dB (filled markers) and 10 dB (hollow/lighter markers) for key representative models
    show_models = [
        "Static Prior #63",
        "Last-Beam Hold (h=4)",
        "BeamLSTM (h=4)",
        "BP-LLM (+PaP, h=4)",
        "RFF-Linear (K=8)",
        "DLCB (K=8)",
        "SAC 4-bit (K=8)",
        "Greedy CRS (K=9)",
        "DLCB (K=12)",
        "DLGF (K=12)",
        "SAC 4-bit (K=12)",
        "DDPG 4-bit (K=12)",
        "BMW-SS Hier (K=12)",
        "PR-Greedy BAI (K=12)",
        "8+7 Local (K=15)",
        "Greedy CRS (K=26)",
        "PR-Greedy BAI (K=26)",
        "Exhaustive DFT-64",
    ]
    ss = sub[sub["model"].isin(show_models)].copy()
    ss["xk"] = ss["pilots_k"].astype(int).map(k_pos_map)

    for para, (col, mk, lbl) in PARADIGM_STYLE.items():
        p_df = ss[ss["paradigm"] == para]
        ax_k.scatter(
            p_df["xk"], p_df["loss_db_20db"], c=col, marker=mk, s=75,
            edgecolors="#111111", linewidths=0.7, zorder=4, label=f"{lbl} (20 dB)",
        )
        ax_k.scatter(
            p_df["xk"], p_df["loss_db_10db"], facecolors="none", edgecolors=col,
            marker=mk, s=62, linewidths=1.5, alpha=0.85, zorder=3,
        )

    # Draw exact 20 dB non-GPS Pareto front AND 10 dB radio-only Pareto front
    pf20 = ss[ss["pareto_k_all_20db"]].sort_values("xk")
    ax_k.plot(pf20["xk"], pf20["loss_db_20db"], color="#111111", lw=2.0, ls="-", zorder=2, label="Pareto front @ 20 dB (all K>=0)")

    pf10_r = ss[ss["pareto_k_radio_10db"]].sort_values("xk")
    ax_k.plot(pf10_r["xk"], pf10_r["loss_db_10db"], color="#e66101", lw=1.9, ls="--", zorder=2, label="Radio Pareto @ 10 dB (K>0, hollow)")

    # Manual clean non-overlapping annotations for key points (20 dB & 10 dB)
    ann_k = [
        ("BP-LLM (+PaP, h=4)", "loss_db_20db", "BP-LLM +PaP (0)", (-6, -20), "#b2182b"),
        ("BeamLSTM (h=4)", "loss_db_20db", "LSTM (0)", (8, 3), "#1f77b4"),
        ("Static Prior #63", "loss_db_20db", "Prior #63 (11.6 dB)", (8, -3), "#555555"),
        ("DLCB (K=8)", "loss_db_20db", "DLCB (8)", (8, -2), "#1f77b4"),
        ("DLCB (K=12)", "loss_db_20db", "DLCB (12) — 0.70 dB", (8, -2), "#1f77b4"),
        ("DLGF (K=12)", "loss_db_20db", "DLGF (12)", (8, -3), "#1f77b4"),
        ("SAC 4-bit (K=12)", "loss_db_20db", "SAC/DDPG (12)", (8, -4), "#2ca02c"),
        ("PR-Greedy BAI (K=26)", "loss_db_20db", "PR-Greedy BAI (26)", (-24, -14), "#2ca02c"),
        ("Greedy CRS (K=26)", "loss_db_20db", "CRS (26)", (6, 4), "#333333"),
        ("Exhaustive DFT-64", "loss_db_20db", "Exh DFT-64", (-44, 10), "#333333"),
        # 10 dB radio Pareto highlights
        ("SAC 4-bit (K=8)", "loss_db_10db", "SAC (8) @10dB", (-55, 8), "#2ca02c"),
        ("DDPG 4-bit (K=12)", "loss_db_10db", "DDPG/SAC (12) @10dB", (7, 5), "#2ca02c"),
        ("Exhaustive DFT-64", "loss_db_10db", "Exh @10dB", (-44, 8), "#555555"),
        ("DLCB (K=12)", "loss_db_10db", "DLCB (12) @10dB", (7, 4), "#1f77b4"),
    ]
    ss_idx = ss.set_index("model")
    for m, col_y, txt, (dx, dy), col_t in ann_k:
        x0, y0 = float(ss_idx.loc[m, "xk"]), float(ss_idx.loc[m, col_y])
        ax_k.annotate(
            txt, xy=(x0, y0), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, color=col_t, fontweight="bold" if "DLCB (12) —" in txt or "@10dB" in txt else "normal",
        )

    ax_k.set_xticks([k_pos_map[k] for k in k_ticks])
    ax_k.set_xticklabels([str(k) for k in k_ticks], fontsize=9.0)
    ax_k.set_xlim(-0.35, 6.75)
    ax_k.set_ylim(0.0, 19.5)
    ax_k.set_xlabel("Online pilot budget K per user (0 = temporal history only; K > 0 = single-shot probing)")
    ax_k.set_ylabel("Mean beamforming loss vs ideal DFT-64 (dB, lower is better)")
    ax_k.set_title("A. Quality vs Pilot Budget K (Filled = 20 dB, Hollow = 10 dB)", fontsize=10.8, fontweight="bold")
    ax_k.grid(alpha=0.28)
    ax_k.legend(loc="upper right", fontsize=7.6, frameon=True)

    # =========================================================================
    # Panel B: Mean Beamforming Loss (dB) vs True N=1 Inference Latency (log10 us)
    # =========================================================================
    # Shaded 3GPP TS 38.211 FR2 (mu=3, 120 kHz) 125 us slot regions
    ax_lat.axvspan(0.005, 125.0, color="#e8f5e9", alpha=0.45, zorder=0)
    ax_lat.axvspan(125.0, 1e4, color="#ffebee", alpha=0.45, zorder=0)
    ax_lat.axvline(125.0, color="#b2182b", ls="--", lw=2.0, zorder=2)
    ax_lat.annotate(
        "3GPP TS 38.211 FR2\nmu=3 (120 kHz) slot\n125 us deadline",
        xy=(125.0, 16.2),
        xytext=(550.0, 16.2),
        ha="left",
        va="center",
        fontsize=8.0,
        color="#b2182b",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#b2182b", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#b2182b", "alpha": 0.92},
    )

    for para, (col, mk, lbl) in PARADIGM_STYLE.items():
        p_df = ss[ss["paradigm"] == para]
        ax_lat.scatter(
            p_df["single_ue_us"], p_df["loss_db_20db"], c=col, marker=mk, s=75,
            edgecolors="#111111", linewidths=0.7, zorder=4, label=f"{lbl} (20 dB)",
        )
        ax_lat.scatter(
            p_df["single_ue_us"], p_df["loss_db_10db"], facecolors="none", edgecolors=col,
            marker=mk, s=62, linewidths=1.5, alpha=0.85, zorder=3,
        )

    # Exact N=1 latency Pareto fronts at 20 dB and 10 dB
    pfl20 = sub[sub["pareto_lat_n1_20db"]].sort_values("single_ue_us")
    ax_lat.plot(pfl20["single_ue_us"], pfl20["loss_db_20db"], color="#111111", lw=2.0, ls="-", zorder=2, label="Latency Pareto @ 20 dB")

    pfl10 = sub[sub["pareto_lat_n1_10db"]].sort_values("single_ue_us")
    ax_lat.plot(pfl10["single_ue_us"], pfl10["loss_db_10db"], color="#e66101", lw=1.9, ls="--", zorder=2, label="Latency Pareto @ 10 dB (hollow)")

    ann_lat = [
        ("Static Prior #63", "loss_db_20db", "Prior #63", (6, 4), "#555555", False),
        ("Last-Beam Hold (h=4)", "loss_db_20db", "Hold (h=4)", (6, 6), "#555555", False),
        ("Greedy CRS (K=9)", "loss_db_20db", "CRS (9)", (-35, 7), "#333333", False),
        ("Exhaustive DFT-64", "loss_db_20db", "Exh DFT-64\n(15 us)", (-52, -16), "#333333", False),
        ("SAC 4-bit (K=12)", "loss_db_20db", "SAC/DDPG (18 us)", (-92, -24), "#2ca02c", True),
        ("DLCB (K=12)", "loss_db_20db", "DLCB (12)\n44.5 us / 0.70 dB", (10, -2), "#1f77b4", False),
        ("DLGF (K=12)", "loss_db_20db", "DLGF (12)", (-48, -10), "#1f77b4", False),
        ("BeamLSTM (h=4)", "loss_db_20db", "LSTM (91 us)", (-54, -22), "#1f77b4", True),
        ("PR-Greedy BAI (K=26)", "loss_db_20db", "PR-Greedy BAI\n(473 us)", (-18, -24), "#2ca02c", False),
        ("PR-Greedy BAI (K=12)", "loss_db_20db", "PR-Gr (12)", (6, 4), "#2ca02c", False),
        ("BP-LLM (+PaP, h=4)", "loss_db_20db", "BP-LLM +PaP\n(3.06 ms, 451 MB)", (-62, -26), "#b2182b", False),
        ("BP-LLM (+PaP, h=4)", "loss_db_10db", "BP-LLM @10dB", (-60, 12), "#b2182b", False),
        ("BeamLSTM (h=4)", "loss_db_10db", "LSTM @10dB", (-50, 9), "#1f77b4", False),
    ]
    for m, col_y, txt, (dx, dy), col_t, use_arr in ann_lat:
        if m not in ss_idx.index:
            continue
        x0, y0 = float(ss_idx.loc[m, "single_ue_us"]), float(ss_idx.loc[m, col_y])
        ax_lat.annotate(
            txt, xy=(x0, y0), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, color=col_t,
            fontweight="bold" if "DLCB (12)" in txt or "BP-LLM +PaP" in txt else "normal",
            arrowprops={"arrowstyle": "-", "color": col_t, "lw": 0.8} if use_arr else None,
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.8} if "DLCB (12)" in txt else None,
        )

    ax_lat.set_xscale("log")
    ax_lat.set_xlim(0.006, 9e3)
    ax_lat.set_ylim(0.0, 19.5)
    ax_lat.set_xlabel("True N=1 online inference latency per UE on RTX 5060 Ti / CPU (us, log10 scale)")
    ax_lat.set_ylabel("Mean beamforming loss vs ideal DFT-64 (dB, lower is better)")
    ax_lat.set_title("B. Quality vs True N=1 Inference Latency & 5G NR FR2 Slot Limit", fontsize=10.8, fontweight="bold")
    ax_lat.grid(which="both", alpha=0.25)
    ax_lat.legend(loc="upper left", fontsize=7.5, frameon=True)

    fig.suptitle(
        "Stage 7B: Unified 4-Paradigm Pareto Fronts on O1_28 (TX_3 -> RX_1, Spatial Tile Split, RTX 5060 Ti)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(FIG_PAR, dpi=150)
    plt.close(fig)
    print(f"Saved: {FIG_PAR}")


def main() -> None:
    df_deg = pd.read_csv(DEG_CSV)
    df_par = pd.read_csv(PAR_CSV)
    plot_degradation(df_deg)
    plot_pareto(df_par)


if __name__ == "__main__":
    main()
