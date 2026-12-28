"""Reproducible Stage 3 (Class A — Step 3.4) summary CSV and 2 diagnostic figures.

Outputs:
  - results/stage3_class_a_all.csv
  - results/stage3_class_a_curves.png   (SNR degradation + local Pareto slice vs K)
  - results/stage3_rx1_error_map.png    (horizontal 2D RX_1 error map: BMW-SS vs Greedy CRS)

Run from repo root:
    .venv/bin/python benchmarks/stage3_step34_plots.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from telecom import build_dft_codebook, load_benchmark_data
from telecom.class_a import (
    build_hierarchical_codebook,
    calibrate_greedy_crs,
    greedy_crs_rank,
    greedy_crs_search,
    hierarchical_search,
)
from telecom.pilots import cell_median_noise_var

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SNR_ORDER = ["SNR=inf", "SNR=20dB", "SNR=10dB", "SNR=0dB"]
SNR_LABELS = ["Noiseless", "20 dB", "10 dB", "0 dB"]


def plot_curves_and_pareto(df: pd.DataFrame, save_path: Path) -> None:
    """Two-panel waveweaver-style summary: within_1db vs SNR and mean_loss vs pilots K."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    series = [
        ("Noisy Exhaustive DFT-64", "Exhaustive (K=64)", "k-o"),
        ("Greedy CRS (d=0.05, K=26)", "Greedy CRS (K=26)", "C2-s"),
        ("Greedy CRS (d=0.20, K=9)", "Greedy CRS (K=9)", "C2--^"),
        ("8 Probes + 7 Local (waveweaver)", "8+7 Local (K=15)", "C0-D"),
        ("Hier BMW-SS (PA-limited)", "Hier BMW-SS (K=12)", "C1-o"),
        ("Hier DEACT (PA-limited)", "Hier DEACT (K=12)", "C3:v"),
    ]
    x_pos = np.arange(len(SNR_ORDER))
    for model_name, label, style in series:
        sub = df[df["model"] == model_name].set_index("condition").loc[SNR_ORDER]
        ax1.plot(x_pos, sub["within_1db"].values * 100.0, style, lw=1.8, ms=5.5, label=label)

    ax1.set_xticks(x_pos, SNR_LABELS)
    ax1.set_ylabel("Users within <= 1 dB of ideal (%)")
    ax1.set_xlabel("Cell-median post-BF SNR")
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc="lower left")
    ax1.set_title("Class A Degradation vs SNR (test, n=4242)")

    # Panel 2: Local Pareto slice (mean_loss_db vs pilots K) at 20 dB and 10 dB
    keep_models = [
        "Noisy Exhaustive DFT-64",
        "Greedy CRS (d=0.05, K=26)",
        "Greedy CRS (d=0.10, K=15)",
        "Greedy CRS (d=0.20, K=9)",
        "8 Probes + 7 Local (waveweaver)",
        "Best of 8 Probes (waveweaver)",
        "Hier BMW-SS (PA-limited)",
        "Hier DEACT (PA-limited)",
    ]
    short_names = {
        "Noisy Exhaustive DFT-64": "Exh (64)",
        "Greedy CRS (d=0.05, K=26)": "CRS (26)",
        "Greedy CRS (d=0.10, K=15)": "CRS (15)",
        "Greedy CRS (d=0.20, K=9)": "CRS (9)",
        "8 Probes + 7 Local (waveweaver)": "8+7 (15)",
        "Best of 8 Probes (waveweaver)": "8-probe (8)",
        "Hier BMW-SS (PA-limited)": "BMW-SS (12)",
        "Hier DEACT (PA-limited)": "DEACT (12)",
    }
    label_offsets = {
        "Exh (64)": (-44, 6),
        "CRS (26)": (-12, 7),
        "CRS (15)": (6, -11),
        "CRS (9)": (6, -10),
        "8+7 (15)": (8, -2),
        "8-probe (8)": (6, 4),
        "BMW-SS (12)": (8, 4),
        "DEACT (12)": (7, -3),
    }
    for cond, color, marker in (("SNR=20dB", "C0", "o"), ("SNR=10dB", "C1", "s")):
        sub = df[(df["condition"] == cond) & (df["model"].isin(keep_models))].sort_values(
            "pilots_k"
        )
        ax2.scatter(sub["pilots_k"], sub["mean_loss_db"], c=color, marker=marker, s=55, label=cond)
        # Highlight Pareto front (lower K, lower mean_loss_db)
        front_k, front_l = [], []
        best_l = np.inf
        for _, r in sub.iterrows():
            if r["mean_loss_db"] < best_l:
                best_l = float(r["mean_loss_db"])
                front_k.append(float(r["pilots_k"]))
                front_l.append(best_l)
        ax2.plot(front_k, front_l, "--", color=color, lw=1.4, alpha=0.8)
        if cond == "SNR=20dB":
            for _, r in sub.iterrows():
                lbl = short_names[r["model"]]
                dx, dy = label_offsets[lbl]
                ax2.annotate(
                    lbl, (r["pilots_k"], r["mean_loss_db"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color="#222222",
                )

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([8, 12, 16, 26, 32, 64], ["8", "12", "16", "26", "32", "64"])
    ax2.set_xlabel("Pilot budget K per user (log2 scale)")
    ax2.set_ylabel("Mean beamforming loss vs ideal DFT-64 (dB)")
    ax2.set_ylim(0, 25)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, title="Pareto front dashed", title_fontsize=7.5)
    ax2.set_title("Class A Local Pareto Slice (20 dB vs 10 dB)")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_rx1_error_map(save_path: Path) -> None:
    """Two horizontal 2D street strips of RX_1 showing spatial error inversion at SNR=20 dB."""
    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    tr, cal, te = ds.train_mask, ds.cal_mask, ds.test_mask
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    tree_bmw = build_hierarchical_codebook(32, 64, method="bmw_ss", pa_limited=True)
    rank = greedy_crs_rank(ds.gain_db[tr], eps_db=1.0)
    sub26, _, _ = calibrate_greedy_crs(rank, ds.gain_db[cal], eps_db=1.0, delta=0.05)

    nv20 = cell_median_noise_var(ds.gain_db[tr], 20.0)
    h_te, g_te, pos_te = ds.h[te], ds.gain_db[te], ds.pos[te]
    pos_seen = ds.pos[tr | cal]
    ideal = g_te.max(axis=1)
    idx = np.arange(len(h_te))

    loss_bmw = ideal - g_te[idx, hierarchical_search(h_te, tree_bmw, nv20, np.random.default_rng(0))["chosen"]]
    loss_crs = ideal - g_te[idx, greedy_crs_search(h_te, w64, sub26, nv20, np.random.default_rng(0))["chosen"]]

    fig, axes = plt.subplots(2, 1, figsize=(12.2, 4.6), sharex=True, sharey=True)
    panels = [
        (axes[0], loss_bmw, "Hier BMW-SS (K=12) at SNR=20 dB — strong near BS (89.5%), breaks far north (32.2%)"),
        (axes[1], loss_crs, "Greedy CRS (d=0.05, K=26) at SNR=20 dB — misses unseen near-BS tile (52.0%), strong far canyon (82-98%)"),
    ]
    sc = None
    for ax, loss_vals, title in panels:
        ax.scatter(pos_seen[:, 1], pos_seen[:, 0], c="#e5e7eb", s=3, marker="s", label="train/cal tiles")
        sc = ax.scatter(
            pos_te[:, 1], pos_te[:, 0], c=np.clip(loss_vals, 0.0, 20.0),
            cmap="RdYlGn_r", vmin=0.0, vmax=20.0, s=5, marker="s",
        )
        ax.scatter(ds.bs_pos[1], ds.bs_pos[0], c="red", marker="*", s=140, zorder=5, label="TX_3")
        ax.axvline(ds.bs_pos[1], color="red", ls=":", lw=0.9, alpha=0.6)
        ax.set_ylabel("Street width x (m)")
        ax.set_ylim(231, 282)
        ax.set_xlim(292, 854)
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.2)
    axes[0].legend(loc="upper left", fontsize=8, framealpha=0.92)
    axes[1].set_xlabel("Main street coordinate y (m) — TX_3 at y = 489.5 m")

    fig.subplots_adjust(right=0.91, hspace=0.35, top=0.91, bottom=0.13, left=0.07)
    cbar_ax = fig.add_axes([0.925, 0.13, 0.018, 0.78])
    fig.colorbar(sc, cax=cbar_ax, label="Beamforming loss vs ideal DFT-64 (dB, clipped at 20)")
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    df = pd.concat(
        [
            pd.read_csv(RES / "stage3_step31.csv"),
            pd.read_csv(RES / "stage3_step32_hier.csv"),
            pd.read_csv(RES / "stage3_step33_crs.csv"),
        ],
        ignore_index=True,
    )
    df.to_csv(RES / "stage3_class_a_all.csv", index=False)
    plot_curves_and_pareto(df, RES / "stage3_class_a_curves.png")
    plot_rx1_error_map(RES / "stage3_rx1_error_map.png")
    print(f"Saved combined CSV ({len(df)} rows): {RES / 'stage3_class_a_all.csv'}")
    print(f"Saved figures: {RES / 'stage3_class_a_curves.png'}, {RES / 'stage3_rx1_error_map.png'}")


if __name__ == "__main__":
    main()
