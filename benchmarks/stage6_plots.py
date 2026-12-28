"""Generate Stage 6 (Class D — BP-LLM vs Class B BeamLSTM) summary figure.

Produces results/stage6_bpllm_vs_lstm.png (3 panels):
  1. Within <= 1 dB vs SNR (h=4, v=10 m/s, K=0 future pilots)
  2. Speed Shift (v=10 -> 20 m/s) & Spatial Zones (FarN vs Red Wedge, h=4, 20 dB)
  3. Hardware Cost Profile on RTX 5060 Ti (log scale: N=1 & Batch Latency, VRAM, Train Time, Params)

Run from repo root:
    MPLCONFIGDIR=/tmp/mpl MPLBACKEND=Agg .venv/bin/python benchmarks/stage6_plots.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LSTM_CSV = ROOT / "results" / "stage4_step44_lstm.csv"
BPLLM_CSV = ROOT / "results" / "stage6_bpllm.csv"
ZONES_CSV = ROOT / "results" / "stage6_bpllm_zones.csv"
LAT_CSV = ROOT / "results" / "stage6_latency_vram.csv"
OUT_FIG = ROOT / "results" / "stage6_bpllm_vs_lstm.png"


def main() -> None:
    df_l = pd.read_csv(LSTM_CSV)
    df_b = pd.read_csv(BPLLM_CSV)
    df_z = pd.read_csv(ZONES_CSV)
    df_lat = pd.read_csv(LAT_CSV)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)

    # --- Panel 1: Within <= 1 dB vs SNR at h=4 (v=10 m/s, K=0 future pilots) ---
    ax = axes[0]
    snrs = ["v10_SNR=inf", "v10_SNR=20dB", "v10_SNR=10dB", "v10_SNR=0dB"]
    x_ticks = np.arange(len(snrs))
    x_labels = ["Noiseless", "20 dB", "10 dB", "0 dB"]

    series = [
        (df_l, "Last-Beam Hold (h=4)", "Last-Beam Hold", "#7f7f7f", "--", "o"),
        (df_l, "LSTM 2x128 (h=4, train v10/20dB)", "Class B: BeamLSTM (2x128)", "#1f77b4", "-", "s"),
        (df_b, "BP-LLM (GPT-2 6L + PaP) (h=4)", "Class D: BP-LLM (+PaP)", "#d62728", "-", "^"),
        (df_b, "BP-LLM (GPT-2 6L, w/o PaP) (h=4)", "Class D: BP-LLM (w/o PaP)", "#ff7f0e", "-.", "D"),
    ]
    for df_src, mname, label, color, ls, mk in series:
        sub = df_src[df_src["model"] == mname].set_index("condition")
        vals = [float(sub.loc[c, "within_1db"]) * 100.0 for c in snrs]
        ax.plot(x_ticks, vals, label=label, color=color, linestyle=ls, marker=mk, lw=2.1, ms=6.5)

    # Majority-class prior reference (#63, K=0)
    ax.axhline(44.2, color="#444444", linestyle=":", lw=1.3, label="Static prior #63 (44.2%)")

    # Direct clean callout at 0 dB in open white space
    ax.annotate(
        "+3.4 p.p. / -0.96 dB\nvs LSTM @ 0 dB",
        xy=(3.0, 49.6),
        xytext=(1.55, 16.5),
        fontsize=8.3,
        color="#b2182b",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#b2182b", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fff5f5", "ec": "#d62728", "alpha": 0.92},
    )

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0, 75)
    ax.set_xlabel("Past-window cell-median SNR (v = 10 m/s)")
    ax.set_ylabel("Users within <= 1 dB of ideal DFT-64 (%)")
    ax.set_title("A. Horizon h=4 (0.4 s) Accuracy vs SNR (K=0)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)

    # --- Panel 2: Speed shift & spatial zones (h=4, SNR=20 dB) ---
    ax = axes[1]
    groups = ["v=10 m/s\n(All test)", "v=20 m/s\n(Shift)", "FarN >700m\n(Canyon)", "Wedge\n480-510m"]
    gx = np.arange(len(groups))
    w = 0.25

    def _get(df_src: pd.DataFrame, mname: str, cond: str) -> float:
        return float(
            df_src[(df_src["model"] == mname) & (df_src["condition"] == cond)]["within_1db"].iloc[0]
        ) * 100.0

    def _get_zone(mname: str, cond: str, zone: str) -> float:
        return float(
            df_z[(df_z["model"] == mname) & (df_z["condition"] == cond) & (df_z["zone"] == zone)][
                "within_1db"
            ].iloc[0]
        ) * 100.0

    # Verified Stage 4 Step 4.4 BeamLSTM zones at v10_SNR=20dB, h=4 (FarN=88.6%, Wedge=2.3%)
    lstm_vals = [
        _get(df_l, "LSTM 2x128 (h=4, train v10/20dB)", "v10_SNR=20dB"),
        _get(df_l, "LSTM 2x128 (h=4, train v10/20dB)", "v20_SNR=20dB"),
        88.6,
        2.3,
    ]
    pap_vals = [
        _get(df_b, "BP-LLM (GPT-2 6L + PaP) (h=4)", "v10_SNR=20dB"),
        _get(df_b, "BP-LLM (GPT-2 6L + PaP) (h=4)", "v20_SNR=20dB"),
        _get_zone("BP-LLM (GPT-2 6L + PaP)", "v10_SNR=20dB", "FarN >700"),
        _get_zone("BP-LLM (GPT-2 6L + PaP)", "v10_SNR=20dB", "Wedge 480-510"),
    ]
    nopap_vals = [
        _get(df_b, "BP-LLM (GPT-2 6L, w/o PaP) (h=4)", "v10_SNR=20dB"),
        _get(df_b, "BP-LLM (GPT-2 6L, w/o PaP) (h=4)", "v20_SNR=20dB"),
        _get_zone("BP-LLM (GPT-2 6L, w/o PaP)", "v10_SNR=20dB", "FarN >700"),
        _get_zone("BP-LLM (GPT-2 6L, w/o PaP)", "v10_SNR=20dB", "Wedge 480-510"),
    ]

    b1 = ax.bar(gx - w, lstm_vals, w, label="BeamLSTM (2x128)", color="#1f77b4", alpha=0.9)
    b2 = ax.bar(gx, pap_vals, w, label="BP-LLM (+PaP)", color="#d62728", alpha=0.9)
    b3 = ax.bar(gx + w, nopap_vals, w, label="BP-LLM (w/o PaP)", color="#ff7f0e", alpha=0.9)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.4,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    ax.set_xticks(gx)
    ax.set_xticklabels(groups, fontsize=8.8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Within <= 1 dB of ideal DFT-64 (%)")
    ax.set_title("B. Speed Shift & Spatial Blind Spot (h=4, 20 dB)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=True, columnspacing=0.9, handletextpad=0.4)

    # --- Panel 3: Hardware Cost Explosion on RTX 5060 Ti (log scale) ---
    ax = axes[2]
    lat_map = df_lat.set_index("model")
    m_lstm = "BeamLSTM (2x128, Class B ref)"
    m_pap = "BP-LLM (GPT-2 6L + PaP)"
    m_nopap = "BP-LLM (GPT-2 6L, w/o PaP)"

    t_lstm = float(df_l[df_l["model"].str.startswith("LSTM")]["train_time_s"].iloc[0])
    t_pap = float(df_b[df_b["model"].str.startswith(m_pap)]["train_time_s"].iloc[0])
    t_nopap = float(df_b[df_b["model"].str.startswith(m_nopap)]["train_time_s"].iloc[0])

    metrics = ["Batch\n(us/UE)", "True N=1\n(us/UE)", "Train\nTime (s)", "Train\nVRAM (MB)", "Params\n(x10^3)"]
    mx = np.arange(len(metrics))
    c_lstm = [
        float(lat_map.loc[m_lstm, "batch_us_per_user"]),
        float(lat_map.loc[m_lstm, "single_ue_us"]),
        t_lstm,
        float(lat_map.loc[m_lstm, "train_peak_vram_mb"]),
        float(lat_map.loc[m_lstm, "n_params_total"]) / 1e3,
    ]
    c_nopap = [
        float(lat_map.loc[m_nopap, "batch_us_per_user"]),
        float(lat_map.loc[m_nopap, "single_ue_us"]),
        t_nopap,
        float(lat_map.loc[m_nopap, "train_peak_vram_mb"]),
        float(lat_map.loc[m_nopap, "n_params_total"]) / 1e3,
    ]
    c_pap = [
        float(lat_map.loc[m_pap, "batch_us_per_user"]),
        float(lat_map.loc[m_pap, "single_ue_us"]),
        t_pap,
        float(lat_map.loc[m_pap, "train_peak_vram_mb"]),
        float(lat_map.loc[m_pap, "n_params_total"]) / 1e3,
    ]

    r1 = ax.bar(mx - w, c_lstm, w, label="BeamLSTM", color="#1f77b4", alpha=0.9)
    r2 = ax.bar(mx, c_nopap, w, label="BP-LLM (w/o PaP)", color="#ff7f0e", alpha=0.9)
    r3 = ax.bar(mx + w, c_pap, w, label="BP-LLM (+PaP)", color="#d62728", alpha=0.9)

    def _fmt(idx: int, v: float) -> str:
        if idx == 4:
            return f"{v / 1000:.1f}M" if v >= 1000 else f"{v:.0f}k"
        return f"{v:.0f}" if v >= 100 else f"{v:.1f}"

    for bars in (r1, r2, r3):
        for idx, bar in enumerate(bars):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.15,
                _fmt(idx, h),
                ha="center",
                va="bottom",
                fontsize=6.9,
                rotation=90,
            )

    ax.set_yscale("log")
    ax.set_ylim(1.0, 5e5)
    ax.set_xticks(mx)
    ax.set_xticklabels(metrics, fontsize=8.3)
    ax.set_ylabel("Measured RTX 5060 Ti cost (log scale)")
    ax.set_title("C. Hardware Cost Profile (Z3, Z4 — log10)")
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Stage 6 (Class D): BP-LLM (Frozen GPT-2 6L) vs Class B BeamLSTM on Spatially-Disjoint O1_28 Trajectories",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=150)
    plt.close(fig)
    print(f"Saved: {OUT_FIG}")


if __name__ == "__main__":
    main()
