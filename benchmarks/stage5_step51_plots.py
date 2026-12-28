"""Reproducible Stage 5 Step 5.1 diagnostic plots (Online Bandits: UCB, PR-ETC, PR-Greedy).

Outputs:
  - results/stage5_step51_bandits_curves.png (Quality vs K, Red Wedge vs FarN, N=1 Latency)
  - results/stage5_step51_rx1_map.png        (Native DeepMIMO O1_28 city map: UCB vs PR-Greedy)

Run from repo root:
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python benchmarks/stage5_step51_plots.py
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
K_LIST = [8, 12, 16, 26]


def plot_step51_curves(
    df_b: pd.DataFrame, df_z: pd.DataFrame, df_lat: pd.DataFrame, save_path: Path
) -> None:
    """Three-panel summary: K-scaling at 20/10 dB, Red Wedge vs FarN, and N=1 latency ladder."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.0))

    # Panel 1: Within <= 1 dB vs Pilot Budget K at SNR=20 dB (solid) and SNR=10 dB (dashed)
    specs = [
        ("UCB", "UCB (unstructured)", "#6b7280", "o"),
        ("PR-ETC", "PR-ETC (power LS)", "#2563eb", "s"),
        ("PR-Greedy amp", "PR-Greedy online (amp)", "#d97706", "^"),
        ("PR-Greedy BAI amp", "PR-Greedy BAI (no-rep)", "#16a34a", "D"),
    ]
    for prefix, lbl, col, mk in specs:
        y20 = [
            float(df_b[(df_b["condition"] == "SNR=20dB") & (df_b["model"] == f"{prefix} (K={k})")]["within_1db"].iloc[0]) * 100.0
            for k in K_LIST
        ]
        y10 = [
            float(df_b[(df_b["condition"] == "SNR=10dB") & (df_b["model"] == f"{prefix} (K={k})")]["within_1db"].iloc[0]) * 100.0
            for k in K_LIST
        ]
        ax1.plot(K_LIST, y20, f"-{mk}", color=col, lw=2.0, ms=6, label=f"{lbl} @20dB")
        ax1.plot(K_LIST, y10, f"--{mk}", color=col, lw=1.2, ms=4.5, alpha=0.6)

    ax1.axhline(91.6, color="#1d4ed8", ls=":", lw=1.2, alpha=0.8, label="Ref: DLCB K=12 @20dB (91.6%)")
    ax1.axhline(73.8, color="#92400e", ls=":", lw=1.2, alpha=0.8, label="Ref: Greedy CRS K=26 @20dB (73.8%)")
    ax1.set_xticks(K_LIST, [str(k) for k in K_LIST])
    ax1.set_xlabel("Pilot budget K per user (dashed = 10 dB)")
    ax1.set_ylabel("Users within <= 1 dB of ideal DFT-64 (%)")
    ax1.set_ylim(0, 102)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.2, loc="upper left")
    ax1.set_title("Online Bandits vs Pilot Budget K (Zero Training)", fontsize=10.2)

    # Panel 2: Red Wedge (480-510) vs Far Canyon (>700) at SNR=20 dB
    def _zval(model: str, zone: str) -> float:
        sub = df_z[(df_z["condition"] == "SNR=20dB") & (df_z["model"] == model) & (df_z["zone"] == zone)]
        return float(sub["within_1db"].iloc[0]) * 100.0

    bars = [
        ("UCB\nK=12", _zval("UCB (K=12)", "Wedge (480-510)"), _zval("UCB (K=12)", "FarN (>700)")),
        ("PR-ETC\nK=12", _zval("PR-ETC (K=12)", "Wedge (480-510)"), _zval("PR-ETC (K=12)", "FarN (>700)")),
        ("PR-Gr\nK=12", _zval("PR-Greedy amp (K=12)", "Wedge (480-510)"), _zval("PR-Greedy amp (K=12)", "FarN (>700)")),
        ("PR-BAI\nK=12", _zval("PR-Greedy BAI amp (K=12)", "Wedge (480-510)"), _zval("PR-Greedy BAI amp (K=12)", "FarN (>700)")),
        ("PR-Gr\nK=26", _zval("PR-Greedy amp (K=26)", "Wedge (480-510)"), _zval("PR-Greedy amp (K=26)", "FarN (>700)")),
        ("PR-BAI\nK=26", _zval("PR-Greedy BAI amp (K=26)", "Wedge (480-510)"), _zval("PR-Greedy BAI amp (K=26)", "FarN (>700)")),
        ("DLGF\nK=12", 34.2, 94.6),
        ("CRS\nK=26", 52.0, 81.9),
        ("DLCB\nK=12", 95.5, 91.6),
    ]
    x = np.arange(len(bars))
    w = 0.36
    ax2.bar(x - w / 2, [b[1] for b in bars], w, color="#dc2626", alpha=0.85, label="Red Wedge (480-510)")
    ax2.bar(x + w / 2, [b[2] for b in bars], w, color="#2563eb", alpha=0.80, label="Far Canyon (>700)")
    ax2.axvline(5.5, color="#374151", ls="--", lw=1.0, alpha=0.7)
    ax2.set_xticks(x, [b[0] for b in bars], fontsize=7.6)
    ax2.set_xlabel("Left of dashed = zero offline training | Right = offline trained/cal", fontsize=7.6)
    ax2.set_ylabel("Within <= 1 dB at SNR = 20 dB (%)")
    ax2.set_ylim(0, 110)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=7.6, loc="upper left")
    ax2.set_title("Spatial Contrast @20 dB: Online vs Offline", fontsize=10.2)

    # Panel 3: Real Single-UE (N=1) Compute Latency Ladder (log10 us/UE)
    def _lat(method: str, k: int) -> float:
        sub = df_lat[(df_lat["method"] == method) & (df_lat["pilots_k"] == k)]
        return float(sub["single_ue_us"].iloc[0])

    lat_items = [
        ("DLCB K=12 (CUDA, batch)", 0.061, "#2563eb"),
        ("Greedy CRS K=26 (CPU)", 1.45, "#d97706"),
        ("UCB K=26 (N=1 CPU)", _lat("UCB (N=1)", 26), "#6b7280"),
        ("PR-ETC L=1 LS K=12", _lat("PR-ETC L=1 VarPro LS (N=1)", 12), "#0284c7"),
        ("PR-ETC L=1 LS K=26", _lat("PR-ETC L=1 VarPro LS (N=1)", 26), "#0284c7"),
        ("PR-Greedy L=1 LS K=12", _lat("PR-Greedy L=1 VarPro LS (N=1)", 12), "#16a34a"),
        ("PR-Greedy L=1 LS K=26", _lat("PR-Greedy L=1 VarPro LS (N=1)", 26), "#16a34a"),
        ("PR-ETC L=2 scipy K=26", _lat("PR-ETC L=2 scipy LS (N=1)", 26), "#9333ea"),
        ("PR-Greedy L=2 scipy K=12", _lat("PR-Greedy L=2 scipy LS (N=1)", 12), "#dc2626"),
        ("PR-Greedy L=2 scipy K=26", _lat("PR-Greedy L=2 scipy LS (N=1)", 26), "#991b1b"),
    ]
    y_pos = np.arange(len(lat_items))
    vals = [it[1] for it in lat_items]
    ax3.barh(y_pos, vals, color=[it[2] for it in lat_items], alpha=0.88)
    ax3.axvline(125.0, color="#111827", ls="--", lw=1.2, label="125-us reference: one mu=3 slot")
    ax3.set_xscale("log")
    ax3.set_xlim(0.03, 3.5e6)
    ax3.set_yticks(y_pos, [it[0] for it in lat_items], fontsize=7.6)
    ax3.invert_yaxis()
    for i, v in enumerate(vals):
        txt = f"{v / 1000.0:.1f} ms" if v >= 1000.0 else (f"{v:.2f} us" if v < 10 else f"{v:.0f} us")
        ax3.text(v * 1.25, i, txt, va="center", fontsize=7.4, color="#111827")
    ax3.set_xlabel("Compute latency per user (us, log scale)")
    ax3.grid(True, axis="x", alpha=0.3)
    ax3.legend(fontsize=7.6, loc="upper right")
    ax3.set_title("Measured Per-UE Runtime (N=1 CPU vs. Batch)", fontsize=10.0)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_step51_rx1_map(save_path: Path) -> None:
    """Two side-by-side native DeepMIMO O1_28 city maps at SNR=20 dB: UCB vs PR-Greedy BAI (K=26)."""
    import deepmimo as dm

    dm.config("scenarios_folder", str((ROOT / "deepmimo_scenarios").resolve()))
    scene = dm.load("o1_28", tx_sets=[4], rx_sets=[0], matrices=[]).scene
    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    losses = dict(np.load(RES / "stage5_step51_losses_20db.npz"))

    pos_seen = ds.pos[ds.train_mask | ds.cal_mask]
    pos_te = ds.pos[ds.test_mask]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 9.0))
    panels = [
        (
            axes[0],
            losses["pr_greedy_amp_k26"],
            "PR-Greedy online (K=26, SNR=20 dB, allow_repeat=True)\nall 74.9% | wedge 92.7% | avg step 12.9 dB",
        ),
        (
            axes[1],
            losses["pr_greedy_bai_amp_k26"],
            "PR-Greedy BAI (K=26, SNR=20 dB, allow_repeat=False)\nall 84.0% | wedge 99.3% | avg step 22.7 dB",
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
            scat_sz=6,
            equal_aspect=True,
            tight=False,
            cbar_title="Loss vs DFT-64 (dB)",
            title=title,
            ax=ax,
        )
        ax.set_xlim(110, 410)
        ax.set_ylim(280, 865)
        ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    df_b = pd.read_csv(RES / "stage5_step51_bandits.csv")
    df_z = pd.read_csv(RES / "stage5_step51_zones.csv")
    df_lat = pd.read_csv(RES / "stage5_step51_latency.csv")

    p1 = RES / "stage5_step51_bandits_curves.png"
    p2 = RES / "stage5_step51_rx1_map.png"
    plot_step51_curves(df_b, df_z, df_lat, p1)
    plot_step51_rx1_map(p2)
    print(f"Saved: {p1}")
    print(f"Saved: {p2}")


if __name__ == "__main__":
    main()
