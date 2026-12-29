"""Generate Stage 7 publication figures with restrained IEEE-style scientific labels:
  1. results/stage7_degradation_heatmap.png — Cross-condition performance matrix (20 dB domain-median SNR)
  2. results/stage7_pareto_4paradigms.png    — Four-paradigm Pareto trade-offs (pilot budget K & N=1 latency)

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
    "Class-A": ("#333333", "o", "Class A: Non-ML / Statistical"),
    "Class-B": ("#1f77b4", "s", "Class B: Classical ML / DL"),
    "Class-C": ("#2ca02c", "^", "Class C: RL / Online Bandits"),
    "Class-D": ("#d62728", "D", "Class D: LLM (BP-LLM)"),
}


def _apply_style() -> None:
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


def plot_degradation(df: pd.DataFrame) -> None:
    conds = [
        ("Clean_TX3_RX1", "Reference (LoS)\nTX_3 → RX_1"),
        ("Phase_15deg", "Phase error\nσ_φ = 15°"),
        ("Phase_30deg", "Phase error\nσ_φ = 30°"),
        ("CrossBS_TX2", "Cross-BS\nTX_2 → RX_1"),
        ("NLoS_RX2_RX3", "Unseen NLoS\nRX_2 + RX_3"),
        ("CrossFreq_O1_60", "Cross-freq\nO1_60 (60 GHz)"),
    ]
    cond_keys = [c[0] for c in conds]
    cond_labels = [c[1] for c in conds]

    # Zero-shot rows (0..15) visually separated from the non-zero-shot adapted row (16)
    model_order = [
        ("Class-A", "Exhaustive DFT-64", "A: Exhaustive DFT-64 (K=64)"),
        ("Class-A", "Greedy CRS (K=26)", "A: Greedy CRS (K=26)"),
        ("Class-A", "Greedy CRS (K=9)", "A: Greedy CRS (K=9)"),
        ("Class-A", "BMW-SS Hier (K=12)", "A: BMW-SS Hier (K=12)"),
        ("Class-A", "Last-Beam Hold (h=4)", "A: Last-Beam Hold (K=0, h=4)"),
        ("Class-B", "DLCB (K=12)", "B: DLCB (K=12, with AGC)"),
        ("Class-B", "DLCB (K=12, no-AGC)", "B: DLCB (K=12, no AGC)"),
        ("Class-B", "DLGF (K=12)", "B: DLGF (K=12, with AGC)"),
        ("Class-B", "RFF-Linear (K=8)", "B: RFF-Linear (K=8, rel. dB)"),
        ("Class-B", "BeamLSTM (h=4)", "B: BeamLSTM (K=0, h=4)"),
        ("Class-C", "PR-Greedy BAI (K=26)", "C: PR-Greedy BAI (K=26, 0-train)"),
        ("Class-C", "PR-Greedy BAI (K=12)", "C: PR-Greedy BAI (K=12, 0-train)"),
        ("Class-C", "DDPG 4-bit (K=12)", "C: DDPG 4-bit (K=12)"),
        ("Class-C", "SAC 4-bit (K=12)", "C: SAC 4-bit (K=12, zero-shot)"),
        ("Class-D", "BP-LLM (+PaP, h=4)", "D: BP-LLM (+PaP, K=0, h=4)"),
        ("Class-D", "BP-LLM (w/o PaP, h=4)", "D: BP-LLM (w/o PaP, K=0, h=4)"),
        ("Non-ZS", "SAC 4-bit (K=12, hw-adapted)", "C*: Phase-impairment-adapted SAC (K=12; not zero-shot)"),
    ]

    piv = df.pivot_table(index="model", columns="condition", values="within_1db") * 100.0
    mat = np.full((len(model_order), len(cond_keys)), np.nan)
    for i, (_, mkey, _) in enumerate(model_order):
        for j, ckey in enumerate(cond_keys):
            if mkey in piv.index and ckey in piv.columns:
                mat[i, j] = piv.loc[mkey, ckey]

    fig, (ax_hm, ax_bar) = plt.subplots(
        1, 2, figsize=(17.8, 8.0), dpi=180, gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad("#ececec")
    im = ax_hm.imshow(mat, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                ax_hm.text(j, i, "—", ha="center", va="center", color="#888888", fontsize=8.3)
            else:
                txt_col = "white" if (v < 28 or v > 84) else "#111111"
                ax_hm.text(
                    j, i, f"{v:.1f}%", ha="center", va="center",
                    color=txt_col, fontsize=8.0, fontweight="bold",
                )

    for y_sep in (4.5, 9.5, 13.5):
        ax_hm.axhline(y_sep, color="#222222", lw=1.2)
    # Prominent double separator isolating the non-zero-shot adapted SAC row
    ax_hm.axhline(15.42, color="#111111", lw=2.2)
    ax_hm.axhline(15.58, color="#111111", lw=1.0)

    ax_hm.set_xticks(np.arange(len(cond_keys)))
    ax_hm.set_xticklabels(cond_labels, fontsize=8.3, fontweight="bold")
    ax_hm.set_yticks(np.arange(len(model_order)))
    y_lbls = ax_hm.set_yticklabels([x[2] for x in model_order], fontsize=8.1)
    y_lbls[-1].set_fontstyle("italic")
    y_lbls[-1].set_fontweight("bold")
    ax_hm.set_title(
        "A. Cross-condition matrix: Within 1 dB (%) at 20 dB domain-median SNR",
        fontsize=10.2, pad=10,
    )
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.032, pad=0.02)
    cbar.set_label("Within 1 dB of ideal DFT-64 (%)", fontsize=8.5)

    # Panel B: Performance under channel impairments and distribution shift
    ax_bar.set_title(
        "B. Performance under channel impairments\nand distribution shift",
        fontsize=10.0, pad=8,
    )
    spot_rows = [
        ("σ_φ=30°: Phase-impairment-adapted SAC*\n(K=12; not zero-shot)", float(piv.loc["SAC 4-bit (K=12, hw-adapted)", "Phase_30deg"]), "#2ca02c"),
        ("σ_φ=30°: DLGF gridless (K=12)", float(piv.loc["DLGF (K=12)", "Phase_30deg"]), "#1f77b4"),
        ("σ_φ=30°: Exhaustive DFT-64", float(piv.loc["Exhaustive DFT-64", "Phase_30deg"]), "#555555"),
        ("σ_φ=30°: DLCB zero-shot (K=12)", float(piv.loc["DLCB (K=12)", "Phase_30deg"]), "#6baed6"),
        ("NLoS: Exhaustive DFT-64", float(piv.loc["Exhaustive DFT-64", "NLoS_RX2_RX3"]), "#555555"),
        ("NLoS: PR-Greedy BAI (K=26)", float(piv.loc["PR-Greedy BAI (K=26)", "NLoS_RX2_RX3"]), "#2ca02c"),
        ("NLoS: BMW-SS Hier (K=12)", float(piv.loc["BMW-SS Hier (K=12)", "NLoS_RX2_RX3"]), "#7f7f7f"),
        ("NLoS: DLCB (K=12, with AGC)", float(piv.loc["DLCB (K=12)", "NLoS_RX2_RX3"]), "#1f77b4"),
        ("NLoS: BeamLSTM (K=0, h=4)", float(piv.loc["BeamLSTM (h=4)", "NLoS_RX2_RX3"]), "#6baed6"),
        ("NLoS: BP-LLM (+PaP, K=0)", float(piv.loc["BP-LLM (+PaP, h=4)", "NLoS_RX2_RX3"]), "#d62728"),
        ("NLoS: SAC 4-bit (K=12)", float(piv.loc["SAC 4-bit (K=12)", "NLoS_RX2_RX3"]), "#74c476"),
        ("NLoS: DLCB (K=12, no AGC)", float(piv.loc["DLCB (K=12, no-AGC)", "NLoS_RX2_RX3"]), "#aec7e8"),
        ("TX_2: BeamLSTM (K=0, h=4)", float(piv.loc["BeamLSTM (h=4)", "CrossBS_TX2"]), "#1f77b4"),
        ("TX_2: BP-LLM (+PaP, K=0)", float(piv.loc["BP-LLM (+PaP, h=4)", "CrossBS_TX2"]), "#d62728"),
        ("O1_60: BeamLSTM (K=0, h=4)", float(piv.loc["BeamLSTM (h=4)", "CrossFreq_O1_60"]), "#1f77b4"),
        ("O1_60: BP-LLM (+PaP, K=0)", float(piv.loc["BP-LLM (+PaP, h=4)", "CrossFreq_O1_60"]), "#d62728"),
    ]
    y_pos = np.arange(len(spot_rows))
    vals = [r[1] for r in spot_rows]
    cols = [r[2] for r in spot_rows]
    labels = [r[0] for r in spot_rows]

    ax_bar.barh(y_pos, vals, color=cols, alpha=0.88, height=0.72, edgecolor="#111111", lw=0.4, zorder=3)
    genie_30 = float(piv.loc["Genie DFT-64 (impaired)", "Phase_30deg"])
    ax_bar.plot([genie_30, genie_30], [-0.5, 3.5], color="#000000", ls="--", lw=1.5, zorder=4)
    for y, v in zip(y_pos, vals, strict=True):
        near_line = y <= 3 and abs(v - genie_30) < 10.0
        ax_bar.text(
            v + 1.2, y, f"{v:.1f}%", va="center", ha="left", fontsize=7.9, fontweight="bold",
            zorder=6,
            bbox={"boxstyle": "square,pad=0.06", "fc": "white", "ec": "none", "alpha": 0.85} if near_line else None,
        )

    ax_bar.text(
        genie_30 + 3.0, 2.95, f"Genie DFT σ_φ=30° ({genie_30:.1f}%)",
        fontsize=7.2, color="#111111", zorder=6,
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#888888", "alpha": 0.94},
    )

    for sep in (3.5, 11.5):
        ax_bar.axhline(sep, color="#444444", ls=":", lw=1.1)

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=7.8)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 97)
    ax_bar.set_xlabel("Within 1 dB of ideal DFT-64 (%)")
    ax_bar.grid(axis="x")

    fig.suptitle(
        "Cross-condition performance (20 dB domain-median SNR; zero-shot unless marked otherwise)",
        fontsize=11.5, y=0.985,
    )
    fig.text(
        0.5, 0.007,
        "*Phase-impairment-adapted SAC (not zero-shot) is trained with scalar RSSI on 5 impaired boards (Δφ ~ N(0, σ_φ²); seeds 10–14). Zero-shot phase columns average 20 boards (seeds 10–29).",
        ha="center", fontsize=7.9, style="italic", color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.025, 1.0, 0.96))
    fig.savefig(FIG_DEG, dpi=180)
    plt.close(fig)
    print(f"Saved: {FIG_DEG}")


def plot_pareto(df: pd.DataFrame) -> None:
    sub = df[~df["input_type"].str.contains("GPS")].copy()
    fig, (ax_k, ax_lat) = plt.subplots(1, 2, figsize=(16.8, 6.6), dpi=180)

    # True log2(K) numeric scale for radio-probing K >= 8; K=0 placed to the left of an explicit axis break
    k_ticks = [0, 8, 9, 12, 15, 26, 64]
    k0_pos = 1.95

    def _k_to_x(k_val: int) -> float:
        return k0_pos if k_val == 0 else float(np.log2(k_val))

    show_models = [
        "Static Prior #63", "Last-Beam Hold (h=4)", "BeamLSTM (h=4)", "BP-LLM (+PaP, h=4)",
        "RFF-Linear (K=8)", "DLCB (K=8)", "SAC 4-bit (K=8)", "Greedy CRS (K=9)",
        "DLCB (K=12)", "DLGF (K=12)", "SAC 4-bit (K=12)", "DDPG 4-bit (K=12)",
        "BMW-SS Hier (K=12)", "PR-Greedy BAI (K=12)", "8+7 Local (K=15)",
        "Greedy CRS (K=26)", "PR-Greedy BAI (K=26)", "Exhaustive DFT-64",
    ]
    ss = sub[sub["model"].isin(show_models)].copy()
    ss["xk"] = ss["pilots_k"].astype(int).map(_k_to_x)

    # Subtle axis-break divider separating K=0 (history-only) from true log2(K) radio-probing axis
    ax_k.axvline(2.48, color="#888888", ls=":", lw=1.2, zorder=1)
    ax_k.text(
        2.48, 0.35, "//", ha="center", va="bottom", fontsize=11.0, fontweight="bold",
        color="#555555", bbox={"boxstyle": "square,pad=0.05", "fc": "white", "ec": "none"},
    )

    for para, (col, mk, lbl) in PARADIGM_STYLE.items():
        p_df = ss[ss["paradigm"] == para]
        ax_k.scatter(
            p_df["xk"], p_df["loss_db_20db"], c=col, marker=mk, s=68,
            edgecolors="#111111", linewidths=0.7, zorder=4, label=f"{lbl} (20 dB)",
        )
        ax_k.scatter(
            p_df["xk"], p_df["loss_db_10db"], facecolors="none", edgecolors=col,
            marker=mk, s=56, linewidths=1.5, alpha=0.85, zorder=3,
        )

    pf20 = ss[ss["pareto_k_all_20db"]].sort_values("xk")
    ax_k.plot(pf20["xk"], pf20["loss_db_20db"], color="#111111", lw=2.0, ls="-", zorder=2, label="Pareto front at 20 dB (K ≥ 0)")

    pf10_r = ss[ss["pareto_k_radio_10db"]].sort_values("xk")
    ax_k.plot(pf10_r["xk"], pf10_r["loss_db_10db"], color="#e66101", lw=1.9, ls="--", zorder=2, label="Radio Pareto front at 10 dB (K > 0, open)")

    ann_k = [
        ("BP-LLM (+PaP, h=4)", "loss_db_20db", "BP-LLM +PaP (0)", (-8, -28), "#b2182b"),
        ("BeamLSTM (h=4)", "loss_db_20db", "LSTM (0)", (7, 4), "#1f77b4"),
        ("Static Prior #63", "loss_db_20db", "Prior #63 (11.6 dB)", (7, -3), "#555555"),
        ("DLCB (K=8)", "loss_db_20db", "DLCB (8)", (-46, -11), "#1f77b4"),
        ("DLCB (K=12)", "loss_db_20db", "DLCB (12) — 0.70 dB", (8, -2), "#1f77b4"),
        ("DLGF (K=12)", "loss_db_20db", "DLGF (12)", (8, -3), "#1f77b4"),
        ("SAC 4-bit (K=12)", "loss_db_20db", "SAC/DDPG (12)", (8, -4), "#2ca02c"),
        ("PR-Greedy BAI (K=26)", "loss_db_20db", "PR-Greedy BAI (26)", (-24, -15), "#2ca02c"),
        ("Greedy CRS (K=26)", "loss_db_20db", "CRS (26)", (6, 4), "#333333"),
        ("Exhaustive DFT-64", "loss_db_20db", "Exhaustive DFT-64", (-64, 10), "#333333"),
        ("SAC 4-bit (K=8)", "loss_db_10db", "SAC (8) @10dB", (-68, 8), "#2ca02c"),
        ("DDPG 4-bit (K=12)", "loss_db_10db", "DDPG/SAC (12) @10dB", (7, 5), "#2ca02c"),
        ("Exhaustive DFT-64", "loss_db_10db", "Exhaustive @10dB", (-66, 8), "#555555"),
        ("DLCB (K=12)", "loss_db_10db", "DLCB (12) @10dB", (7, 4), "#1f77b4"),
    ]
    ss_idx = ss.set_index("model")
    for m, col_y, txt, (dx, dy), col_t in ann_k:
        x0, y0 = float(ss_idx.loc[m, "xk"]), float(ss_idx.loc[m, col_y])
        ax_k.annotate(
            txt, xy=(x0, y0), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.4, color=col_t,
            fontweight="bold" if "DLCB (12) —" in txt or "@10dB" in txt else "normal",
        )

    ax_k.set_xticks([_k_to_x(k) for k in k_ticks])
    ax_k.set_xticklabels([str(k) for k in k_ticks], fontsize=8.8)
    ax_k.set_xlim(1.68, 6.42)
    ax_k.set_ylim(0.0, 19.5)
    ax_k.set_xlabel("Pilot budget (K) (K = 0 history-only separated by //; true log₂(K) scale for K ≥ 8)")
    ax_k.set_ylabel("Mean beamforming loss vs. ideal DFT-64 (dB)")
    ax_k.set_title("A. Mean beamforming loss vs. pilot budget (filled = 20 dB, open = 10 dB)", fontsize=10.2)
    ax_k.grid(True)
    ax_k.legend(loc="upper right", fontsize=7.4, frameon=True)

    # Panel B: Mean beamforming loss vs. single-UE inference time (N=1) + 125-us slot reference
    ax_lat.axvline(125.0, color="#666666", ls="--", lw=1.8, zorder=2)
    ax_lat.annotate(
        "125-µs reference:\none μ=3 slot\n(3GPP TS 38.211)",
        xy=(125.0, 16.2),
        xytext=(550.0, 16.2),
        ha="left", va="center", fontsize=8.0, color="#333333", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#888888", "alpha": 0.94},
    )

    for para, (col, mk, lbl) in PARADIGM_STYLE.items():
        p_df = ss[ss["paradigm"] == para]
        ax_lat.scatter(
            p_df["single_ue_us"], p_df["loss_db_20db"], c=col, marker=mk, s=68,
            edgecolors="#111111", linewidths=0.7, zorder=4, label=f"{lbl} (20 dB)",
        )
        ax_lat.scatter(
            p_df["single_ue_us"], p_df["loss_db_10db"], facecolors="none", edgecolors=col,
            marker=mk, s=56, linewidths=1.5, alpha=0.85, zorder=3,
        )

    pfl20 = sub[sub["pareto_lat_n1_20db"]].sort_values("single_ue_us")
    ax_lat.plot(pfl20["single_ue_us"], pfl20["loss_db_20db"], color="#111111", lw=2.0, ls="-", zorder=2, label="Latency Pareto at 20 dB")

    pfl10 = sub[sub["pareto_lat_n1_10db"]].sort_values("single_ue_us")
    ax_lat.plot(pfl10["single_ue_us"], pfl10["loss_db_10db"], color="#e66101", lw=1.9, ls="--", zorder=2, label="Latency Pareto at 10 dB (open)")

    ann_lat = [
        ("Static Prior #63", "loss_db_20db", "Prior #63", (6, 4), "#555555", False),
        ("Last-Beam Hold (h=4)", "loss_db_20db", "Hold (h=4)", (6, 6), "#555555", False),
        ("Greedy CRS (K=9)", "loss_db_20db", "CRS (9)", (-42, 2), "#333333", False),
        ("Exhaustive DFT-64", "loss_db_20db", "Exhaustive DFT-64\n(15 µs)", (-66, -16), "#333333", False),
        ("SAC 4-bit (K=12)", "loss_db_20db", "SAC/DDPG (18 µs)", (-96, -24), "#2ca02c", True),
        ("DLCB (K=12)", "loss_db_20db", "DLCB (12)\n44.5 µs / 0.70 dB", (10, -2), "#1f77b4", False),
        ("DLGF (K=12)", "loss_db_20db", "DLGF (12)", (-48, -10), "#1f77b4", False),
        ("BeamLSTM (h=4)", "loss_db_20db", "LSTM (91 µs)", (-56, -22), "#1f77b4", True),
        ("PR-Greedy BAI (K=26)", "loss_db_20db", "PR-Greedy BAI\n(473 µs)", (-18, -24), "#2ca02c", False),
        ("PR-Greedy BAI (K=12)", "loss_db_20db", "PR-Gr (12)", (6, 4), "#2ca02c", False),
        ("BP-LLM (+PaP, h=4)", "loss_db_20db", "BP-LLM +PaP\n(3.06 ms, 451 MB)", (-68, -26), "#b2182b", False),
        ("BP-LLM (+PaP, h=4)", "loss_db_10db", "BP-LLM @10dB", (-62, 12), "#b2182b", False),
        ("BeamLSTM (h=4)", "loss_db_10db", "LSTM @10dB", (24, 16), "#1f77b4", True),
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
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85} if "DLCB (12)" in txt else None,
        )

    ax_lat.set_xscale("log")
    ax_lat.set_xlim(0.006, 9e3)
    ax_lat.set_ylim(0.0, 19.5)
    ax_lat.set_xlabel("Single-UE inference time (N=1, µs, log scale) — RTX 5060 Ti / CPU")
    ax_lat.set_ylabel("Mean beamforming loss vs. ideal DFT-64 (dB)")
    ax_lat.set_title("B. Mean beamforming loss vs. single-UE latency (N=1)", fontsize=10.2)
    ax_lat.grid(which="both")
    ax_lat.legend(loc="upper left", fontsize=7.3, frameon=True)

    fig.suptitle(
        "Four-paradigm Pareto trade-offs on O1_28 (TX_3 → RX_1, 30×30 m tile split, RTX 5060 Ti)",
        fontsize=11.5, y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(FIG_PAR, dpi=180)
    plt.close(fig)
    print(f"Saved: {FIG_PAR}")


def main() -> None:
    _apply_style()
    df_deg = pd.read_csv(DEG_CSV)
    df_par = pd.read_csv(PAR_CSV)
    plot_degradation(df_deg)
    plot_pareto(df_par)


if __name__ == "__main__":
    main()
