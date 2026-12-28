"""Reproducible Stage 5 Step 5.2 figures (DDPG vs SAC: beam patterns, CDF, Pareto & RX_1 map).

Outputs:
  - results/stage5_step52_rl_patterns_and_cdf.png (RL beam envelope, 20 dB CDF, 10 dB Pareto)
  - results/stage5_step52_rx1_map.png             (Native DeepMIMO O1_28 city map: clean & 40% fb)

Run from repo root:
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python benchmarks/stage5_step52_plots.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def _envelope_db(codebook: np.ndarray, u_grid: np.ndarray) -> np.ndarray:
    """Compute max_k |w_k^H a(u)|^2 in dB relative to full 32-element coherent array peak."""
    n_ant = codebook.shape[1]
    n = np.arange(n_ant, dtype=np.float64)
    a = (np.exp(1j * np.pi * np.outer(u_grid, n)) / np.sqrt(n_ant)).astype(np.complex64)
    pat = np.abs(codebook @ a.conj().T) ** 2  # (K, G), peak = 1.0 (0 dB)
    return 10.0 * np.log10(np.max(pat, axis=0) + 1e-12)


def plot_patterns_cdf_pareto(
    npz: dict[str, np.ndarray],
    df_rl: pd.DataFrame,
    df_a: pd.DataFrame,
    df_42: pd.DataFrame,
    df_43: pd.DataFrame,
    df_51: pd.DataFrame,
    save_path: Path,
) -> None:
    """Three-panel figure: learned RL beam envelopes, 20 dB loss CDF, and 10 dB Pareto slice."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 5.0))

    # Panel 1: Learned 4-bit RL Beam Envelopes across spatial frequency u = sin(phi)
    u_grid = np.linspace(-1.0, 1.0, 512)
    ax1.axvspan(-0.6, 0.6, color="#fee2e2", alpha=0.55, label="Unseen Red Wedge sector")
    for key, lbl, col, ls, lw in [
        ("sac_k12_fb0", "SAC K=12 (fb=0%)", "#16a34a", "-", 2.0),
        ("ddpg_k12_fb0", "DDPG K=12 (fb=0%)", "#2563eb", "--", 1.5),
        ("sac_k12_fb40", "SAC K=12 (40% corrupted feedback)", "#d97706", "-", 1.9),
        ("ddpg_k12_fb40", "DDPG K=12 (40% corrupted feedback)", "#dc2626", "-", 1.9),
    ]:
        ax1.plot(u_grid, _envelope_db(npz[key], u_grid), ls, color=col, lw=lw, label=lbl)
    ax1.set_xlabel("Spatial frequency u = sin(phi) (canyon at u = +/-1)")
    ax1.set_ylabel("Max codebook envelope gain (dB rel. peak)")
    ax1.set_xlim(-1.0, 1.0)
    ax1.set_ylim(-28.0, 1.5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.6, loc="lower center")
    ax1.set_title("Learned 4-Bit RL Beam Envelopes (K=12)", fontsize=10.2)

    # Panel 2: Loss CDF at SNR=20 dB (comparing RL clean, RL 40% fb, PR-Greedy BAI, DLCB)
    loss_dlcb = np.load(RES / "stage4_step42_losses_20db.npz")["cb_k12"]
    loss_bai = np.load(RES / "stage5_step51_losses_20db.npz")["pr_greedy_bai_amp_k26"]
    cdf_specs = [
        (loss_dlcb, "Class-B: DLCB K=12 (91.6%)", "#1d4ed8", ":", 1.6),
        (loss_bai, "Class-C: PR-Greedy BAI K=26 (84.0%)", "#0f766e", "-.", 1.7),
        (npz["loss20_sac_k12_fb0"], "Class-C: SAC K=12 clean fb (63.7%)", "#16a34a", "-", 2.1),
        (npz["loss20_ddpg_k12_fb0"], "Class-C: DDPG K=12 clean fb (62.7%)", "#2563eb", "--", 1.5),
        (npz["loss20_sac_k12_fb40"], "Class-C: SAC K=12, 40% corrupted fb (34.1%)", "#d97706", "-", 2.0),
        (npz["loss20_ddpg_k12_fb40"], "Class-C: DDPG K=12, 40% corrupted fb (4.6%)", "#dc2626", "-", 2.0),
    ]
    for lv, lbl, col, ls, lw in cdf_specs:
        xs = np.sort(lv)
        ys = np.arange(1, len(xs) + 1) / float(len(xs)) * 100.0
        ax2.plot(xs, ys, ls, color=col, lw=lw, label=lbl)
    ax2.axvline(1.0, color="#111827", ls="--", lw=1.0, alpha=0.7)
    ax2.text(1.3, 6.0, "1 dB\nthreshold", fontsize=7.5, color="#111827")
    ax2.set_xlim(-1.0, 26.0)
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("Beamforming loss vs ideal DFT-64 at SNR=20 dB (dB)")
    ax2.set_ylabel("CDF of test users (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.3, loc="lower right")
    ax2.set_title("Loss CDF @20 dB: Clean vs. 40% Corrupted Feedback", fontsize=10.2)

    # Panel 3: Updated 3-Paradigm Pareto Slice at SNR=10 dB (Class A + Class B + Class C)
    pts = [
        ("Class-A", "Exh (64)", 64, float(df_a[(df_a["condition"] == "SNR=10dB") & (df_a["model"] == "Noisy Exhaustive DFT-64")]["mean_loss_db"].iloc[0]), (-44, 6)),
        ("Class-A", "CRS (26)", 26, float(df_a[(df_a["condition"] == "SNR=10dB") & (df_a["model"] == "Greedy CRS (d=0.05, K=26)")]["mean_loss_db"].iloc[0]), (5, -10)),
        ("Class-A", "CRS (9)", 9, float(df_a[(df_a["condition"] == "SNR=10dB") & (df_a["model"] == "Greedy CRS (d=0.20, K=9)")]["mean_loss_db"].iloc[0]), (5, -2)),
        ("Class-B", "RFF-Lin (8)", 8, float(df_43[(df_43["condition"] == "SNR=10dB") & (df_43["model"] == "RFF-Linear (8 probes, train 20dB)")]["mean_loss_db"].iloc[0]), (5, 4)),
        ("Class-B", "DLCB (12)", 12, float(df_42[(df_42["condition"] == "SNR=10dB") & (df_42["model"] == "DLCB (K=12, train 20dB)")]["mean_loss_db"].iloc[0]), (6, 3)),
        ("Class-B", "DLGF (12)", 12, float(df_42[(df_42["condition"] == "SNR=10dB") & (df_42["model"] == "DLGF (K=12, train 20dB)")]["mean_loss_db"].iloc[0]), (6, 3)),
        ("Class-C", "PR-BAI (26)", 26, float(df_51[(df_51["condition"] == "SNR=10dB") & (df_51["model"] == "PR-Greedy BAI amp (K=26)")]["mean_loss_db"].iloc[0]), (-20, 7)),
        ("Class-C", "DDPG (8)", 8, float(df_rl[(df_rl["condition"] == "SNR=10dB") & (df_rl["model"] == "DDPG (K=8, fb=0%)")]["mean_loss_db"].iloc[0]), (-6, -15)),
        ("Class-C", "SAC (12)", 12, float(df_rl[(df_rl["condition"] == "SNR=10dB") & (df_rl["model"] == "SAC (K=12, fb=0%)")]["mean_loss_db"].iloc[0]), (8, 1)),
        ("Class-C", "DDPG (12)", 12, float(df_rl[(df_rl["condition"] == "SNR=10dB") & (df_rl["model"] == "DDPG (K=12, fb=0%)")]["mean_loss_db"].iloc[0]), (-56, -12)),
    ]
    p_df = pd.DataFrame(pts, columns=["cls", "lbl", "k", "loss", "off"]).sort_values(["k", "loss"])
    for cls, col, mk in [("Class-A", "#d97706", "s"), ("Class-B", "#2563eb", "o"), ("Class-C", "#16a34a", "D")]:
        part = p_df[p_df["cls"] == cls]
        ax3.scatter(part["k"], part["loss"], c=col, marker=mk, s=58, zorder=4, label=cls)

    fk, fl, best_l = [], [], np.inf
    for _, r in p_df.iterrows():
        if r["loss"] < best_l - 1e-6:
            best_l = float(r["loss"])
            fk.append(float(r["k"]))
            fl.append(best_l)
    ax3.plot(fk, fl, "--", color="#111827", lw=1.4, alpha=0.8, zorder=3, label="Pareto front")

    for _, r in p_df.iterrows():
        dx, dy = r["off"]
        ax3.annotate(r["lbl"], (r["k"], r["loss"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.6)

    ax3.set_xscale("log", base=2)
    ax3.set_xticks([8, 9, 12, 26, 64], ["8", "9", "12", "26", "64"])
    ax3.set_xlim(7.0, 74)
    ax3.set_ylim(6.0, 14.0)
    ax3.set_xlabel("Pilot budget K per user (log2)")
    ax3.set_ylabel("Mean loss vs ideal DFT-64 at SNR=10 dB (dB)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=7.6, loc="upper right")
    ax3.set_title("3-Paradigm Pareto Slice @10 dB (RL Enters Front)", fontsize=10.2)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_rl_rx1_map(npz: dict[str, np.ndarray], save_path: Path) -> None:
    """Three native DeepMIMO O1_28 city maps at SNR=20 dB: SAC clean vs DDPG 40% vs SAC 40%."""
    import deepmimo as dm

    dm.config("scenarios_folder", str((ROOT / "deepmimo_scenarios").resolve()))
    scene = dm.load("o1_28", tx_sets=[4], rx_sets=[0], matrices=[]).scene
    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    pos_seen = ds.pos[ds.train_mask | ds.cal_mask]
    pos_te = ds.pos[ds.test_mask]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 8.6))
    panels = [
        (
            axes[0],
            npz["loss20_sac_k12_fb0"],
            "SAC K=12 (clean feedback, SNR=20 dB)\nFarN 87.2% | South 88.6% | Near-BS 2.4%",
        ),
        (
            axes[1],
            npz["loss20_ddpg_k12_fb40"],
            "DDPG K=12 (40% corrupted feedback, SNR=20 dB)\nall 4.6% | FarN 1.8%",
        ),
        (
            axes[2],
            npz["loss20_sac_k12_fb40"],
            "SAC K=12 (40% corrupted feedback, SNR=20 dB)\nall 34.1% | FarN 61.1%",
        ),
    ]
    for ax, lv, title in panels:
        scene.plot(proj_3d=False, title=False, ax=ax)
        ax.scatter(pos_seen[:, 0], pos_seen[:, 1], c="#d1d5db", s=3, alpha=0.5, label="train/cal")
        dm.plot_coverage(
            pos_te,
            np.clip(lv, -1, 20),
            bs_pos=ds.bs_pos,
            cmap="RdYlGn_r",
            lims=(-1, 20),
            scat_sz=5,
            equal_aspect=True,
            tight=False,
            cbar_title="Loss vs DFT-64 (dB)",
            title=title,
            ax=ax,
        )
        ax.set_xlim(110, 410)
        ax.set_ylim(280, 865)
        ax.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    npz = dict(np.load(RES / "stage5_step52_codebooks.npz"))
    df_rl = pd.read_csv(RES / "stage5_step52_rl.csv")
    df_a = pd.read_csv(RES / "stage3_class_a_all.csv")
    df_42 = pd.read_csv(RES / "stage4_step42_dlgf.csv")
    df_43 = pd.read_csv(RES / "stage4_step43_rff_cc.csv")
    df_51 = pd.read_csv(RES / "stage5_step51_bandits.csv")

    p1 = RES / "stage5_step52_rl_patterns_and_cdf.png"
    p2 = RES / "stage5_step52_rx1_map.png"
    plot_patterns_cdf_pareto(npz, df_rl, df_a, df_42, df_43, df_51, p1)
    plot_rl_rx1_map(npz, p2)
    print(f"Saved: {p1}")
    print(f"Saved: {p2}")


if __name__ == "__main__":
    main()
