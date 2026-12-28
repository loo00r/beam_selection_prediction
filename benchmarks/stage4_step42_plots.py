"""Reproducible Stage 4 (Steps 4.1-4.2) intermediate diagnostic figures (Class B vs Class A).

Outputs:
  - results/stage4_step42_curves.png        (SNR degradation + Class A+B Pareto slice vs K)
  - results/stage4_rx1_dlcb_vs_dlgf_map.png (horizontal 2D RX_1 loss map at SNR=20 dB)

Run from repo root:
    .venv/bin/python benchmarks/stage4_step42_plots.py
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

from telecom import load_benchmark_data
from telecom.dlgf_models import fit_dlcb, fit_dlgf, predict_dlcb_cuda, predict_dlgf_cuda
from telecom.pilots import cell_median_noise_var

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SNR_ORDER = ["SNR=inf", "SNR=20dB", "SNR=10dB", "SNR=0dB"]
SNR_LABELS = ["Noiseless", "20 dB", "10 dB", "0 dB"]


def _plot_single_pareto(ax: plt.Axes, sub: pd.DataFrame, title: str, offsets: dict[str, tuple[int, int]]) -> None:
    """Plot a single-SNR Pareto slice with every point labeled and colored by paradigm."""
    short = {
        "Noisy Exhaustive DFT-64": "Exh (64)",
        "Greedy CRS (d=0.05, K=26)": "CRS (26)",
        "Greedy CRS (d=0.20, K=9)": "CRS (9)",
        "Hier BMW-SS (PA-limited)": "BMW-SS (12)",
        "MLP (8 probes + top-3)": "MLP 8+3 (11)",
        "DLCB (K=8, train 20dB)": "DLCB (8)",
        "DLCB (K=12, train 20dB)": "DLCB (12)",
        "DLGF (K=8, train 20dB)": "DLGF (8)",
        "DLGF (K=12, train 20dB)": "DLGF (12)",
    }
    sub = sub.sort_values(["pilots_k", "mean_loss_db"])

    for paradigm, color, marker in (("Class-A", "#d97706", "s"), ("Class-B", "#2563eb", "o")):
        part = sub[sub["paradigm"] == paradigm]
        ax.scatter(part["pilots_k"], part["mean_loss_db"], c=color, marker=marker, s=58, zorder=4, label=paradigm)

    # Pareto front (lower K, lower mean_loss_db)
    front_k, front_l = [], []
    best_l = np.inf
    for _, r in sub.iterrows():
        if r["mean_loss_db"] < best_l - 1e-6:
            best_l = float(r["mean_loss_db"])
            front_k.append(float(r["pilots_k"]))
            front_l.append(best_l)
    ax.plot(front_k, front_l, "--", color="#111827", lw=1.4, alpha=0.75, zorder=3, label="Pareto front")

    for _, r in sub.iterrows():
        lbl = short[r["model"]]
        dx, dy = offsets[lbl]
        ax.annotate(
            lbl, (r["pilots_k"], r["mean_loss_db"]),
            xytext=(dx, dy), textcoords="offset points", fontsize=7.8, color="#111827",
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 9, 11, 12, 26, 64], ["8", "9", "11", "12", "26", "64"])
    ax.set_xlim(7.2, 74)
    ax.set_xlabel("Pilot budget K per user (log2)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right")
    ax.set_title(title, fontsize=10.5)


def plot_class_b_vs_a(df_a: pd.DataFrame, df_41: pd.DataFrame, df_42: pd.DataFrame, save_path: Path) -> None:
    """Three-panel comparison: SNR curves + separate clean Pareto slices at 20 dB and 10 dB."""
    df = pd.concat([df_a, df_41, df_42], ignore_index=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.7))

    series = [
        ("Noisy Exhaustive DFT-64", "A: Exhaustive (K=64)", "k--o", 1.5, 0.8),
        ("Greedy CRS (d=0.20, K=9)", "A: Greedy CRS (K=9)", "C2--^", 1.4, 0.85),
        ("Hier BMW-SS (PA-limited)", "A: BMW-SS (K=12)", "C7:v", 1.4, 0.8),
        ("MLP (8 probes + top-3)", "B: MLP 8+3 (K=11, clean)", "C4-d", 1.6, 0.9),
        ("DLCB (K=12, train 20dB)", "B: DLCB (K=12, 20dB)", "C0-s", 2.2, 1.0),
        ("DLCB (K=8, train 20dB)", "B: DLCB (K=8, 20dB)", "C0--o", 1.7, 0.95),
        ("DLGF (K=12, train 20dB)", "B: DLGF (K=12, 20dB)", "C1-P", 2.0, 1.0),
    ]
    x_pos = np.arange(len(SNR_ORDER))
    for model_name, label, style, lw, alpha in series:
        sub = df[df["model"] == model_name].set_index("condition").loc[SNR_ORDER]
        ax1.plot(x_pos, sub["within_1db"].values * 100.0, style, lw=lw, ms=5.5, alpha=alpha, label=label)

    ax1.set_xticks(x_pos, SNR_LABELS)
    ax1.set_ylabel("Users within <= 1 dB of ideal DFT-64 (%)")
    ax1.set_xlabel("Cell-median post-BF SNR")
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5, loc="lower left")
    ax1.set_title("Class B (4.1-4.2) vs Class A Across SNR", fontsize=10.5)

    keep = [
        "Noisy Exhaustive DFT-64",
        "Greedy CRS (d=0.05, K=26)",
        "Greedy CRS (d=0.20, K=9)",
        "Hier BMW-SS (PA-limited)",
        "MLP (8 probes + top-3)",
        "DLCB (K=8, train 20dB)",
        "DLCB (K=12, train 20dB)",
        "DLGF (K=8, train 20dB)",
        "DLGF (K=12, train 20dB)",
    ]
    offsets_20 = {
        "Exh (64)": (-44, 7),
        "CRS (26)": (6, 2),
        "CRS (9)": (6, 2),
        "BMW-SS (12)": (7, -10),
        "MLP 8+3 (11)": (-36, 8),
        "DLCB (8)": (6, 4),
        "DLCB (12)": (7, -3),
        "DLGF (8)": (6, 2),
        "DLGF (12)": (7, -3),
    }
    offsets_10 = {
        "Exh (64)": (-44, 7),
        "CRS (26)": (6, 3),
        "CRS (9)": (-14, -14),
        "BMW-SS (12)": (7, -3),
        "MLP 8+3 (11)": (-58, -11),
        "DLCB (8)": (6, 2),
        "DLCB (12)": (7, 3),
        "DLGF (8)": (6, 4),
        "DLGF (12)": (7, -10),
    }

    sub20 = df[(df["condition"] == "SNR=20dB") & (df["model"].isin(keep))]
    sub10 = df[(df["condition"] == "SNR=10dB") & (df["model"].isin(keep))]
    _plot_single_pareto(ax2, sub20, "Pareto Slice at SNR = 20 dB (in-dist)", offsets_20)
    _plot_single_pareto(ax3, sub10, "Pareto Slice at SNR = 10 dB (OOD -10 dB)", offsets_10)
    ax2.set_ylabel("Mean beamforming loss vs ideal DFT-64 (dB)")
    ax2.set_ylim(0, 12.0)
    ax3.set_ylim(5.5, 19.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_dlcb_vs_dlgf_map(save_path: Path) -> None:
    """Two side-by-side native DeepMIMO O1_28 city maps at SNR=20 dB: DLCB vs DLGF (K=12)."""
    import deepmimo as dm

    dm.config("scenarios_folder", str((ROOT / "deepmimo_scenarios").resolve()))
    scene = dm.load("o1_28", tx_sets=[4], rx_sets=[0], matrices=[]).scene
    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    losses_path = RES / "stage4_step42_losses_20db.npz"

    if losses_path.exists():
        losses = dict(np.load(losses_path))
        loss_cb, loss_gf = losses["cb_k12"], losses["gf_k12"]
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA RTX 5060 Ti required to compute DLCB/DLGF losses.")
        tr, cal, te = ds.train_mask, ds.cal_mask, ds.test_mask
        nv20 = cell_median_noise_var(ds.gain_db[tr], 20.0)
        cb = fit_dlcb(
            ds.h[tr], ds.best[tr], ds.h[cal], ds.best[cal],
            delta_train=ds.delta_train, train_noise_var=nv20, n_probes=12, seed=0, device="cuda",
        )
        gf = fit_dlgf(
            ds.h[tr], ds.h[cal],
            delta_train=ds.delta_train, train_noise_var=nv20, n_probes=12, seed=0, device="cuda",
        )
        h_te, g_te = ds.h[te], ds.gain_db[te]
        ideal = g_te.max(axis=1)
        h_te_gpu = torch.from_numpy((h_te / ds.delta_train).astype(np.complex64)).cuda()
        loss_cb = (ideal - g_te[np.arange(len(h_te)), predict_dlcb_cuda(cb, h_te_gpu, nv20, seed=0)["chosen"]]).astype(np.float32)
        loss_gf = (ideal - predict_dlgf_cuda(gf, h_te, h_te_gpu, nv20, seed=0)["achieved_gain_db"]).astype(np.float32)
        np.savez_compressed(losses_path, cb_k12=loss_cb, gf_k12=loss_gf)

    pos_seen = ds.pos[ds.train_mask | ds.cal_mask]
    pos_te = ds.pos[ds.test_mask]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 9.0))
    for ax, lv, title in [
        (axes[0], loss_cb, "DLCB (K=12, SNR=20 dB)\nwedge 95.5% | far canyon 91.6%"),
        (axes[1], loss_gf, "DLGF (K=12, SNR=20 dB)\nblue = gain > ideal DFT-64 (+0.25 dB) | near-BS 34.2%"),
    ]:
        scene.plot(proj_3d=False, title=False, ax=ax)
        ax.scatter(pos_seen[:, 0], pos_seen[:, 1], c="#d1d5db", s=3, alpha=0.5, label="train/cal")
        dm.plot_coverage(
            pos_te, np.clip(lv, -1, 20), bs_pos=ds.bs_pos, cmap="RdYlGn_r", lims=(-1, 20),
            scat_sz=6, equal_aspect=True, tight=False, cbar_title="Loss vs DFT-64 (dB)",
            title=title, ax=ax,
        )
        beats = lv < -0.25
        if np.any(beats):
            ax.scatter(
                pos_te[beats, 0], pos_te[beats, 1], c="#2563eb", s=6, zorder=4,
                label="gain > ideal DFT-64 (+0.25 dB)",
            )
        ax.set_xlim(110, 410)
        ax.set_ylim(280, 865)
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    df_a = pd.read_csv(RES / "stage3_class_a_all.csv")
    df_41 = pd.read_csv(RES / "stage4_step41.csv")
    df_42 = pd.read_csv(RES / "stage4_step42_dlgf.csv")

    plot_class_b_vs_a(df_a, df_41, df_42, RES / "stage4_step42_curves.png")
    plot_dlcb_vs_dlgf_map(RES / "stage4_rx1_dlcb_vs_dlgf_map.png")
    print(f"Saved: {RES / 'stage4_step42_curves.png'}")
    print(f"Saved: {RES / 'stage4_rx1_dlcb_vs_dlgf_map.png'}")


if __name__ == "__main__":
    main()
