"""Generate all Stage 8 article figures with restrained IEEE-style scientific labels:
  0. results/fig_s8_0_o1_28_scene_uk.png     (3D + 2D DeepMIMO O1_28 geometry, DFT-64 beams & tile split)
  1. results/fig_s8_1_rss_case_study.png     (Example pilot measurements and fitted L=1 reward profiles)
  2. results/fig_s8_2_convergence_vs_k.png   (Bandit performance & per-pilot relative gain loss vs. K)
  3. results/fig_s8_3_loss_histograms.png    (Binned distribution of beamforming loss at K=12 and K=26)
  4. results/fig_s8_4_rx1_4paradigm_maps.png (Spatial beamforming-loss maps on RX_1 with O1_28 buildings)
  5. results/fig_s8_5_latency_spectrum.png   (Per-UE inference/runtime: N=1 vs. batch + 125-us slot ref)

Run from repo root:
    MPLCONFIGDIR=/tmp/mpl MPLBACKEND=Agg .venv/bin/python benchmarks/stage8_paper_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from telecom import build_dft_codebook, load_benchmark_data
from telecom.bandits import (
    build_pr_dictionary,
    pr_etc_bandit,
    pr_greedy_bandit,
    ucb_bandit,
)
from telecom.pilots import cell_median_noise_var

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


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


def _load_o1_scene():
    import deepmimo as dm

    dm.config("scenarios_folder", str((ROOT / "deepmimo_scenarios").resolve()))
    return dm.load("o1_28", tx_sets=[4], rx_sets=[0], matrices=[]).scene


def _fit_l1_curve_db(
    arms: np.ndarray,
    obs_pow: np.ndarray,
    g_amp: np.ndarray,
    g_pow: np.ndarray,
    *,
    loss: str = "amplitude",
) -> tuple[np.ndarray, int]:
    """Reconstruct L=1 Variable-Projection surrogate LS RSS profile (dB) across all 64 beams."""
    phi = g_pow if loss == "power" else g_amp
    y = obs_pow if loss == "power" else np.sqrt(np.maximum(obs_pow, 0.0))
    phi_sub = phi[arms]
    num = y @ phi_sub
    den = np.sum(phi_sub**2, axis=0) + 1e-30
    best_g = int(np.argmax((num**2) / den))
    alpha = float(max(num[best_g] / den[best_g], 1e-30))
    pred_pow = (alpha * g_pow[:, best_g]) if loss == "power" else ((alpha * g_amp[:, best_g]) ** 2)
    return 10.0 * np.log10(pred_pow + 1e-30), int(np.argmax(pred_pow))


def fig0_scenario_overview(ds, scene) -> None:
    """Native DeepMIMO 3D + 2D best-beam + 30x30 m spatial tile-split overview."""
    fig = plt.figure(figsize=(17.2, 6.4), dpi=180)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.28)

    # Panel A: Native 3D DeepMIMO scene
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    scene.plot(proj_3d=True, ax=ax3d, title=False)
    ax3d.scatter([float(ds.bs_pos[0])], [float(ds.bs_pos[1])], [6.0], c="#d62728", marker="*", s=140, zorder=10)
    ax3d.set_xlabel("x (m)", fontsize=8.5, labelpad=4)
    ax3d.set_ylabel("y (m)", fontsize=8.5, labelpad=4)
    ax3d.set_zlabel("z (m)", fontsize=8.5, labelpad=2)
    ax3d.set_title("A. 3D Urban Scene (O1_28, 32 buildings)", fontsize=10.1, pad=8)

    # Panel B: Native 2D optimal DFT-64 beam map
    ax2 = fig.add_subplot(gs[0, 1])
    scene.plot(proj_3d=False, ax=ax2, title=False)
    sc_b = ax2.scatter(
        ds.pos[:, 0], ds.pos[:, 1], c=ds.best, cmap="twilight", vmin=0, vmax=63,
        s=2.2, marker="s", zorder=4, rasterized=True,
    )
    ax2.scatter([float(ds.bs_pos[0])], [float(ds.bs_pos[1])], c="#d62728", marker="*", s=160, zorder=7)
    ax2.scatter([287.504], [389.504], c="#1f77b4", marker="^", s=75, edgecolors="#111", lw=0.6, zorder=7)
    ax2.text(90, 622, "RX_2\n(NLoS)", ha="center", va="center", fontsize=7.6, color="#444444", fontweight="bold")
    ax2.text(425, 622, "RX_3\n(NLoS)", ha="center", va="center", fontsize=7.6, color="#444444", fontweight="bold")
    ax2.set_xlim(10, 495)
    ax2.set_ylim(250, 900)
    ax2.set_xlabel("x (m)", fontsize=8.8)
    ax2.set_ylabel("y (m)", fontsize=8.8)
    ax2.set_title("B. Optimal DFT-64 Beam on RX_1", fontsize=10.1, pad=8)
    leg_b = [
        Patch(facecolor="#9b72cf", alpha=0.75, label="O1_28 buildings"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#d62728", markersize=11, label="TX_3 (reference BS)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#1f77b4", markeredgecolor="#111", markersize=7, label="TX_2 (cross-BS shift)"),
    ]
    ax2.legend(handles=leg_b, loc="lower right", fontsize=7.3, frameon=True)
    cb1 = fig.colorbar(sc_b, ax=ax2, fraction=0.044, pad=0.02)
    cb1.set_label("Optimal beam index b* (0..63, cyclic)", fontsize=8.2)

    # Panel C: Native 2D 30x30 m spatial tile split + evaluation zones
    ax3 = fig.add_subplot(gs[0, 2])
    scene.plot(proj_3d=False, ax=ax3, title=False)
    sp_code = np.where(ds.train_mask, 0, np.where(ds.cal_mask, 1, 2))
    sp_cmap = ListedColormap(["#1f77b4", "#ff7f0e", "#d62728"])
    sp_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], sp_cmap.N)
    ax3.scatter(
        ds.pos[:, 0], ds.pos[:, 1], c=sp_code, cmap=sp_cmap, norm=sp_norm,
        s=2.2, marker="s", zorder=4, rasterized=True,
    )
    ax3.scatter([float(ds.bs_pos[0])], [float(ds.bs_pos[1])], c="#000000", marker="*", s=160, zorder=7)
    ax3.annotate(
        "Near-BS wedge\n(y = 480–510 m)",
        xy=(255, 495), xytext=(45, 478), fontsize=7.6, fontweight="bold", color="#b2182b",
        arrowprops={"arrowstyle": "->", "color": "#b2182b", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#b2182b", "alpha": 0.9},
    )
    ax3.annotate(
        "Far canyon (FarN)\n(y > 700 m)",
        xy=(255, 735), xytext=(35, 760), fontsize=7.6, fontweight="bold", color="#1b2a4a",
        arrowprops={"arrowstyle": "->", "color": "#1b2a4a", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#1b2a4a", "alpha": 0.9},
    )
    leg_sp = [
        Patch(facecolor="#1f77b4", label="train: 24 tiles (11 751 UEs)"),
        Patch(facecolor="#ff7f0e", label="cal: 8 tiles (4 394 UEs)"),
        Patch(facecolor="#d62728", label="test: 8 tiles (4 242 UEs)"),
    ]
    ax3.set_xlim(10, 495)
    ax3.set_ylim(250, 900)
    ax3.set_xlabel("x (m)", fontsize=8.8)
    ax3.set_ylabel("y (m)", fontsize=8.8)
    ax3.set_title("C. 30×30 m Spatial Tile Split (test_core = 2 654)", fontsize=9.8, pad=8)
    ax3.legend(handles=leg_sp, loc="lower right", fontsize=7.2, frameon=True)

    fig.suptitle(
        "DeepMIMO v4 O1_28 Scenario (28 GHz, 32×1 ULA, 64-beam DFT): Geometry, Optimal Beams, and Spatial Split",
        fontsize=11.3, y=0.985,
    )
    fig.text(
        0.5, 0.012,
        "test_core (2 654 UEs) excludes test UEs within 5.0 m of train ∪ cal; TX_3 → RX_1 contains 20 387 LoS UEs at 1.0 m grid spacing.",
        ha="center", fontsize=8.0, style="italic", color="#444444",
    )
    fig.subplots_adjust(left=0.03, right=0.98, top=0.875, bottom=0.11, wspace=0.26)
    out = RES / "fig_s8_0_o1_28_scene_uk.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved: {out}")


def fig1_rss_case_study(
    ds,
    w64: np.ndarray,
    pr_dict: tuple[np.ndarray, np.ndarray],
    nv20: float,
) -> None:
    """Example pilot measurements and fitted L=1 reward profiles (near-BS success vs. FarN failure)."""
    pos_te = ds.pos[ds.test_mask]
    h_te = ds.h[ds.test_mask]
    g_te = ds.gain_db[ds.test_mask]
    b_te = ds.best[ds.test_mask]
    g_amp, g_pow = pr_dict
    noise_db = float(10.0 * np.log10(nv20 + 1e-30))

    wedge_cand = np.flatnonzero(
        (pos_te[:, 1] >= 492) & (pos_te[:, 1] <= 502) & (b_te >= 36) & (b_te <= 48)
    )
    u_wedge = int(wedge_cand[len(wedge_cand) // 2])

    local_snr = g_te.max(axis=1) - noise_db
    farn_cand = np.flatnonzero(
        (pos_te[:, 1] >= 730) & (pos_te[:, 1] <= 745) & (local_snr >= 10.0) & (local_snr <= 12.5)
    )
    u_farn = int(farn_cand[len(farn_cand) // 2])
    farn_seed = 0
    for s_try in range(50):
        out_try = pr_etc_bandit(
            h_te[u_farn : u_farn + 1], w64, nv20, 12, loss="power",
            pr_dict=pr_dict, rng=np.random.default_rng(s_try),
        )
        out_g_try = pr_greedy_bandit(
            h_te[u_farn : u_farn + 1], w64, nv20, 12, loss="amplitude", allow_repeat=False,
            pr_dict=pr_dict, rng=np.random.default_rng(s_try),
        )
        l_e = float(g_te[u_farn].max() - g_te[u_farn, int(out_try["chosen"][0])])
        l_g = float(g_te[u_farn].max() - g_te[u_farn, int(out_g_try["chosen"][0])])
        if l_e > 15.0 and l_g > 10.0:
            farn_seed = s_try
            break

    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.7), dpi=180)
    beams = np.arange(64)

    cases = [
        (axes[0], u_wedge, "A. Near-BS user (high local SNR, sidelobes above noise floor)", 7, False),
        (axes[1], u_farn, f"B. FarN user — illustrative failure case (seed={farn_seed}, low local SNR)", farn_seed, True),
    ]

    for ax, u_idx, title_pref, seed, is_failure in cases:
        hu = h_te[u_idx : u_idx + 1]
        gu = g_te[u_idx]
        bu = int(b_te[u_idx])
        snr_u = float(gu.max() - noise_db)
        x_m, y_m = float(pos_te[u_idx, 0]), float(pos_te[u_idx, 1])

        etc_out = pr_etc_bandit(
            hu, w64, nv20, 12, loss="power", pr_dict=pr_dict,
            rng=np.random.default_rng(seed), return_history=True,
        )
        prg_out = pr_greedy_bandit(
            hu, w64, nv20, 12, loss="amplitude", allow_repeat=False, pr_dict=pr_dict,
            rng=np.random.default_rng(seed), return_history=True,
        )
        arms_etc = etc_out["arms"][0]
        obs_etc = etc_out["obs"][0]
        arms_prg = prg_out["arms"][0]
        obs_prg = prg_out["obs"][0]

        fit_etc_db, _fit_etc_b = _fit_l1_curve_db(arms_etc, obs_etc, g_amp, g_pow, loss="power")
        fit_prg_db, fit_prg_b = _fit_l1_curve_db(arms_prg, obs_prg, g_amp, g_pow, loss="amplitude")

        ch_etc = int(etc_out["chosen"][0])
        ch_prg = int(prg_out["chosen"][0])
        loss_etc = float(gu.max() - gu[ch_etc])
        loss_prg = float(gu.max() - gu[ch_prg])

        y_lo = noise_db - 18.0
        y_hi = float(gu.max()) + 6.5

        ax.plot(beams, gu, color="#1b2a4a", lw=2.2, label="Noiseless beamforming-gain profile", zorder=3)
        ax.axhline(noise_db, color="#d62728", ls="--", lw=1.5, label=f"Thermal noise floor ({noise_db:.1f} dB)", zorder=2)
        ax.fill_between(beams, noise_db - 25, noise_db, color="#f5f5f5", alpha=0.8, zorder=1)

        lbl_etc = (
            f"Fitted (L=1) reward profile — PR-ETC → b#{ch_etc} (loss {loss_etc:.2f} dB"
            + ("; poor fit)" if is_failure and loss_etc > 10.0 else ")")
        )
        lbl_prg = (
            f"Fitted (L=1) reward profile — PR-Greedy BAI → b#{ch_prg} (loss {loss_prg:.2f} dB"
            + ("; poor fit)" if is_failure and loss_prg > 10.0 else ")")
        )
        ax.plot(beams, fit_etc_db, color="#ff7f0e", ls=":", lw=1.6, alpha=0.92, label=lbl_etc)
        ax.plot(beams, fit_prg_db, color="#2ca02c", ls="-.", lw=1.8, alpha=0.95, label=lbl_prg)

        ax.scatter(
            arms_etc, 10.0 * np.log10(obs_etc + 1e-30), facecolors="none", edgecolors="#ff7f0e",
            marker="o", s=54, lw=1.5, zorder=5, label="Noisy pilot measurements — PR-ETC (K=12)",
        )
        ax.scatter(
            arms_prg, 10.0 * np.log10(obs_prg + 1e-30), c="#2ca02c",
            marker="^", s=52, edgecolors="#111111", lw=0.6, zorder=6, label="Noisy pilot measurements — PR-Greedy BAI (K=12)",
        )
        ax.scatter([bu], [gu[bu]], c="#1b2a4a", marker="*", s=165, zorder=7, label=f"True optimal DFT-64 beam b#{bu}")

        if is_failure:
            peak_y = min(float(fit_prg_db[fit_prg_b]), y_hi - 1.2)
            txt_x = 12 if fit_prg_b > 28 else 36
            ax.annotate(
                f"Poor fit / failed parameter estimate\n(PR-Greedy peak at b#{fit_prg_b}, true b#{bu})",
                xy=(fit_prg_b, peak_y),
                xytext=(txt_x, y_hi - 4.2),
                fontsize=7.6, color="#1b5e20", fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.2},
                bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#2ca02c", "alpha": 0.92},
            )

        ax.set_xlim(-1, 64)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel("DFT-64 codebook beam index (b = 0 .. 63)")
        ax.set_ylabel("Received power / beamforming gain (dB)")
        ax.set_title(
            f"{title_pref}\npos = ({x_m:.0f}, {y_m:.0f}) m | local SNR = {snr_u:+.1f} dB",
            fontsize=9.6,
        )
        ax.grid(True)
        ax.legend(loc="lower left" if is_failure else "upper left", fontsize=7.0, frameon=True)

    fig.suptitle(
        "Example pilot measurements and fitted reward profiles (O1_28, TX_3 → RX_1, K = 12, domain-median SNR = 20 dB)",
        fontsize=11.2, y=0.988,
    )
    fig.text(
        0.5, 0.008,
        "Plotted probes and L=1 Variable-Projection fits use the exact noisy measurements observed by each bandit run. Panel B is a selected failure example, not a random draw.",
        ha="center", fontsize=7.9, style="italic", color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.028, 1.0, 0.945))
    out = RES / "fig_s8_1_rss_case_study.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved: {out}")


def fig2_convergence_vs_k(
    ds,
    w64: np.ndarray,
    pr_dict: tuple[np.ndarray, np.ndarray],
) -> None:
    """Bandit performance vs. pilot budget K (terminal loss and mean per-pilot relative gain loss)."""
    h_te = ds.h[ds.test_mask]
    g_te = ds.gain_db[ds.test_mask]
    n_u = len(h_te)
    rows = np.arange(n_u)
    ideal_db = g_te.max(axis=1)
    g_lin = 10.0 ** (g_te.astype(np.float64) / 10.0)
    ideal_lin = g_lin.max(axis=1)

    ks = [2, 4, 6, 8, 10, 12, 16, 20, 26]
    algos = [
        ("UCB (heuristic)", "#7f7f7f", "--", "o"),
        ("PR-ETC (power LS)", "#ff7f0e", "-.", "s"),
        ("PR-Greedy (repeated pulls)", "#1f77b4", "-", "^"),
        ("PR-Greedy (no repeated pulls; BAI)", "#2ca02c", "-", "D"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.4), dpi=180, sharex=True)

    for col_i, snr_db in enumerate((20.0, 10.0)):
        nv = cell_median_noise_var(ds.gain_db[ds.train_mask], snr_db)
        final_mean: dict[str, list[float]] = {a[0]: [] for a in algos}
        final_se: dict[str, list[float]] = {a[0]: [] for a in algos}
        rel_mean: dict[str, list[float]] = {a[0]: [] for a in algos}
        rel_se: dict[str, list[float]] = {a[0]: [] for a in algos}

        for k in ks:
            outs = {
                "UCB (heuristic)": ucb_bandit(h_te, w64, nv, k, rng=np.random.default_rng(100 + k), return_history=True),
                "PR-ETC (power LS)": pr_etc_bandit(h_te, w64, nv, k, loss="power", pr_dict=pr_dict, rng=np.random.default_rng(200 + k), return_history=True),
                "PR-Greedy (repeated pulls)": pr_greedy_bandit(h_te, w64, nv, k, loss="amplitude", allow_repeat=True, pr_dict=pr_dict, rng=np.random.default_rng(300 + k), return_history=True),
                "PR-Greedy (no repeated pulls; BAI)": pr_greedy_bandit(h_te, w64, nv, k, loss="amplitude", allow_repeat=False, pr_dict=pr_dict, rng=np.random.default_rng(400 + k), return_history=True),
            }
            for name, out in outs.items():
                ch = out["chosen"]
                loss_u = ideal_db - g_te[rows, ch]
                final_mean[name].append(float(np.mean(loss_u)))
                final_se[name].append(float(np.std(loss_u, ddof=1) / np.sqrt(n_u)))

                arms = out["arms"]
                step_lin = np.take_along_axis(g_lin, arms, axis=1)
                rel_u = np.mean(1.0 - step_lin / ideal_lin[:, None], axis=1)
                rel_mean[name].append(float(np.mean(rel_u)))
                rel_se[name].append(float(np.std(rel_u, ddof=1) / np.sqrt(n_u)))

        ax_top, ax_bot = axes[0, col_i], axes[1, col_i]
        for name, col, ls, mk in algos:
            fm, fs = np.array(final_mean[name]), np.array(final_se[name])
            rm, rs = np.array(rel_mean[name]), np.array(rel_se[name])

            ax_top.plot(ks, fm, color=col, ls=ls, marker=mk, lw=2.0, ms=5.5, label=name)
            ax_top.fill_between(ks, fm - fs, fm + fs, color=col, alpha=0.16)

            ax_bot.plot(ks, rm, color=col, ls=ls, marker=mk, lw=2.0, ms=5.5, label=name)
            ax_bot.fill_between(ks, rm - rs, rm + rs, color=col, alpha=0.16)

        ax_top.set_title(
            f"Mean terminal beamforming loss vs. pilot budget (K) — SNR = {int(snr_db)} dB",
            fontsize=10.1,
        )
        ax_top.set_ylabel("Mean terminal beamforming loss (dB)")
        ax_top.set_ylim(2.0, 29.0)
        ax_top.grid(True)
        ax_top.legend(loc="upper right", fontsize=7.9, frameon=True)

        ax_bot.set_title(
            f"Mean per-pilot relative gain loss vs. pilot budget (K) — SNR = {int(snr_db)} dB",
            fontsize=10.1,
        )
        ax_bot.set_xlabel("Pilot budget (K) (measurements per UE)")
        ax_bot.set_ylabel(r"Mean per-pilot relative gain loss, $\frac{1}{K}\sum_{t=1}^{K}(1 - g_t / g^*)$")
        ax_bot.set_ylim(0.35, 1.02)
        ax_bot.set_xticks(ks)
        ax_bot.grid(True)
        ax_bot.legend(loc="lower left", fontsize=7.9, frameon=True)

    fig.suptitle(
        "Bandit performance vs. pilot budget (O1_28, TX_3 → RX_1, domain-median SNR = 20 and 10 dB)",
        fontsize=11.3, y=0.988,
    )
    fig.text(
        0.5, 0.007,
        "Shaded bands denote ±1 SE across test UEs (N = 4 242) for a single run per K (not across repeated algorithm seeds). Bottom panels show mean per-pilot relative gain loss, distinct from random-baseline-normalized N-Regret.",
        ha="center", fontsize=7.9, style="italic", color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.025, 1.0, 0.958))
    out = RES / "fig_s8_2_convergence_vs_k.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved: {out}")


def fig3_loss_histograms() -> None:
    """Binned distribution of beamforming loss at K=12 and K=26."""
    z3 = np.load(RES / "stage3_losses_20db.npz")
    z4 = np.load(RES / "stage4_step42_losses_20db.npz")
    z51 = np.load(RES / "stage5_step51_losses_20db.npz")
    z52 = np.load(RES / "stage5_step52_codebooks.npz")

    bins = [-np.inf, 1.0, 3.0, 10.0, 20.0, np.inf]
    bin_labels = ["≤1 dB", "1–3 dB", "3–10 dB", "10–20 dB", ">20 dB"]
    bx = np.arange(len(bin_labels))
    w = 0.20

    panels = [
        (
            "A. Fixed pilot budget K = 12 (20 dB SNR, N = 4 242 test UEs)",
            [
                ("Class A: BMW-SS (K=12)", z3["bmw_k12"], "#7f7f7f"),
                ("Class B: DLCB (K=12)", z4["cb_k12"], "#1f77b4"),
                ("Class C: SAC 4-bit (K=12)", z52["loss20_sac_k12_fb0"], "#2ca02c"),
                ("Class C: PR-Greedy BAI (K=12)", z51["pr_greedy_bai_amp_k12"], "#ff7f0e"),
            ],
        ),
        (
            "B. Fixed pilot budget K = 26 (20 dB SNR, N = 4 242 test UEs)",
            [
                ("Class A: Greedy CRS (K=26)", z3["crs_k26"], "#555555"),
                ("Class C: PR-ETC (K=26)", z51["pr_etc_k26"], "#ff7f0e"),
                ("Class C: PR-Greedy (repeated pulls, K=26)", z51["pr_greedy_amp_k26"], "#1f77b4"),
                ("Class C: PR-Greedy (no repeated pulls; BAI, K=26)", z51["pr_greedy_bai_amp_k26"], "#2ca02c"),
            ],
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.5), dpi=180, sharey=True)
    for ax, (title, series) in zip(axes, panels, strict=True):
        offsets = np.linspace(-1.5 * w, 1.5 * w, len(series))
        for off, (lbl, arr, col) in zip(offsets, series, strict=True):
            assert len(arr) == 4242 and np.all(np.isfinite(arr)), f"Invalid loss array for {lbl}"
            hist, _ = np.histogram(arr, bins=bins)
            pct = hist / float(len(arr)) * 100.0
            bars = ax.bar(bx + off, pct, w, label=lbl, color=col, alpha=0.88, edgecolor="#111111", lw=0.5)
            for bar, p_val in zip(bars, pct, strict=True):
                if p_val >= 3.0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        bar.get_height() + 1.1,
                        f"{p_val:.0f}%",
                        ha="center", va="bottom", fontsize=7.2,
                    )
        ax.set_xticks(bx)
        ax.set_xticklabels(bin_labels, fontsize=9.0)
        ax.set_xlabel("Beamforming loss relative to exhaustive DFT-64 (dB)")
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=10.2)
        ax.grid(axis="y")
        ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    axes[0].set_ylabel("Share of test UEs (%)")
    fig.suptitle(
        "Binned distribution of beamforming loss (O1_28, TX_3 → RX_1, 20 dB domain-median SNR)",
        fontsize=11.3, y=0.988,
    )
    fig.text(
        0.5, 0.008,
        "All models evaluated on the identical N = 4 242 test UEs (verified: zero missing/NaN entries).",
        ha="center", fontsize=7.9, style="italic", color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.028, 1.0, 0.94))
    out = RES / "fig_s8_3_loss_histograms.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved: {out}")


def fig4_rx1_4paradigm_maps(ds, scene) -> None:
    """Spatial beamforming-loss maps at 20 dB SNR overlaid on native DeepMIMO O1_28 buildings."""
    z3 = np.load(RES / "stage3_losses_20db.npz")
    z4 = np.load(RES / "stage4_step42_losses_20db.npz")
    z51 = np.load(RES / "stage5_step51_losses_20db.npz")
    z52 = np.load(RES / "stage5_step52_codebooks.npz")

    pos_seen = ds.pos[ds.train_mask | ds.cal_mask]
    pos_te = ds.pos[ds.test_mask]
    y_te = pos_te[:, 1]
    m_wedge = (y_te >= 480) & (y_te <= 510)
    m_farn = y_te > 700

    strips = [
        ("Class A: Greedy CRS (K=26)", z3["crs_k26"]),
        ("Class B: DLCB (K=12)", z4["cb_k12"]),
        ("Class C: PR-Greedy BAI (K=26)", z51["pr_greedy_bai_amp_k26"]),
        ("Class C: SAC 4-bit (K=12)", z52["loss20_sac_k12_fb0"]),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16.8, 7.6), dpi=180, sharex=True, sharey=True)
    sc = None
    for idx, (ax, (title, loss_arr)) in enumerate(zip(axes, strips, strict=True)):
        w_all = float(np.mean(loss_arr <= 1.0) * 100.0)
        w_wed = float(np.mean(loss_arr[m_wedge] <= 1.0) * 100.0)
        w_far = float(np.mean(loss_arr[m_farn] <= 1.0) * 100.0)

        scene.plot(proj_3d=False, ax=ax, title=False)
        ax.scatter(
            pos_seen[:, 0], pos_seen[:, 1], c="#d5dce4", s=2.2, marker="s",
            zorder=3, rasterized=True,
        )
        sc = ax.scatter(
            pos_te[:, 0], pos_te[:, 1], c=np.clip(loss_arr, 0.0, 20.0),
            cmap="RdYlGn_r", vmin=0.0, vmax=20.0, s=4.0, marker="s", zorder=4, rasterized=True,
        )
        ax.axhline(float(ds.bs_pos[1]), color="#d62728", ls=":", lw=1.0, alpha=0.75, zorder=5)
        ax.scatter([float(ds.bs_pos[0])], [float(ds.bs_pos[1])], c="#d62728", marker="*", s=160, zorder=7)

        ax.set_xlim(155, 365)
        ax.set_ylim(265, 890)
        ax.set_xlabel("Street width x (m)", fontsize=8.6)
        if idx == 0:
            ax.set_ylabel("Main street coordinate y (m)", fontsize=9.0)
            leg_m = [
                Patch(facecolor="#9b72cf", alpha=0.75, label="O1_28 buildings"),
                Patch(facecolor="#d5dce4", edgecolor="#999", label="train/cal tiles"),
                Line2D([0], [0], marker="*", color="w", markerfacecolor="#d62728", markersize=11, label="BS TX_3"),
            ]
            ax.legend(handles=leg_m, loc="lower right", fontsize=7.5, frameon=True)
        else:
            ax.set_ylabel("")
        ax.set_title(
            f"{title}\nAll: {w_all:.1f}% ({loss_arr.mean():.2f} dB)\nWedge: {w_wed:.1f}% | FarN: {w_far:.1f}%",
            fontsize=9.0, pad=6,
        )
        ax.grid(alpha=0.22)

    fig.suptitle(
        "Spatial beamforming-loss maps at 20 dB SNR (O1_28, TX_3 → RX_1, 30×30 m tile split)",
        fontsize=11.3, y=0.985,
    )
    fig.text(
        0.5, 0.012,
        "Color scale: green = low beamforming loss (0 dB), red = high loss (clipped at 20 dB); grey = train/cal tiles.",
        ha="center", fontsize=8.0, style="italic", color="#444444",
    )
    fig.subplots_adjust(left=0.055, right=0.912, top=0.855, bottom=0.095, wspace=0.10)
    cax = fig.add_axes([0.927, 0.095, 0.015, 0.76])
    assert sc is not None
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("Beamforming loss relative to exhaustive DFT-64 (dB; values clipped at 20 dB)", fontsize=8.7)

    out = RES / "fig_s8_4_rx1_4paradigm_maps.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved: {out}")


def fig5_latency_spectrum() -> None:
    """Per-UE inference/runtime across all four paradigms (single-UE N=1 vs. batch-amortized)."""
    df_p = pd.read_csv(RES / "stage7_pareto_master.csv").set_index("model")
    df_l51 = pd.read_csv(RES / "stage5_step51_latency.csv")

    l2_etc = float(df_l51[(df_l51["method"] == "PR-ETC L=2 scipy LS (N=1)") & (df_l51["pilots_k"] == 26)]["single_ue_us"].iloc[0])
    l2_prg = float(df_l51[(df_l51["method"] == "PR-Greedy L=2 scipy LS (N=1)") & (df_l51["pilots_k"] == 26)]["single_ue_us"].iloc[0])

    entries = [
        ("Greedy CRS (K=9, CPU)", "Class-A", df_p.loc["Greedy CRS (K=9)", "batch_us_per_user"], df_p.loc["Greedy CRS (K=9)", "single_ue_us"]),
        ("Exhaustive DFT-64 (CPU)", "Class-A", df_p.loc["Exhaustive DFT-64", "batch_us_per_user"], df_p.loc["Exhaustive DFT-64", "single_ue_us"]),
        ("SAC / DDPG 4-bit (K=12, CUDA)", "Class-C", df_p.loc["SAC 4-bit (K=12)", "batch_us_per_user"], df_p.loc["SAC 4-bit (K=12)", "single_ue_us"]),
        ("RFF-Linear (K=8, CUDA)", "Class-B", df_p.loc["RFF-Linear (K=8)", "batch_us_per_user"], df_p.loc["RFF-Linear (K=8)", "single_ue_us"]),
        ("PR-ETC L=1 VarPro (K=26, CPU)", "Class-C", df_p.loc["PR-ETC (K=26)", "batch_us_per_user"], df_p.loc["PR-ETC (K=26)", "single_ue_us"]),
        ("DLCB (K=12, digital CUDA)", "Class-B", df_p.loc["DLCB (K=12)", "batch_us_per_user"], df_p.loc["DLCB (K=12)", "single_ue_us"]),
        ("DLGF (K=12, digital CUDA)", "Class-B", df_p.loc["DLGF (K=12)", "batch_us_per_user"], df_p.loc["DLGF (K=12)", "single_ue_us"]),
        ("BMW-SS Hierarchical (K=12, CPU)", "Class-A", df_p.loc["BMW-SS Hier (K=12)", "batch_us_per_user"], df_p.loc["BMW-SS Hier (K=12)", "single_ue_us"]),
        ("BeamLSTM 2×128 (K=0, CUDA)", "Class-B", df_p.loc["BeamLSTM (h=4)", "batch_us_per_user"], df_p.loc["BeamLSTM (h=4)", "single_ue_us"]),
        ("PR-Greedy BAI L=1 (K=12, CPU)", "Class-C", df_p.loc["PR-Greedy BAI (K=12)", "batch_us_per_user"], df_p.loc["PR-Greedy BAI (K=12)", "single_ue_us"]),
        ("PR-Greedy BAI L=1 (K=26, CPU)", "Class-C", df_p.loc["PR-Greedy BAI (K=26)", "batch_us_per_user"], df_p.loc["PR-Greedy BAI (K=26)", "single_ue_us"]),
        ("BP-LLM w/o PaP (GPT-2 6L, CUDA)", "Class-D", df_p.loc["BP-LLM (w/o PaP, h=4)", "batch_us_per_user"], df_p.loc["BP-LLM (w/o PaP, h=4)", "single_ue_us"]),
        ("BP-LLM + PaP (GPT-2 6L, CUDA)", "Class-D", df_p.loc["BP-LLM (+PaP, h=4)", "batch_us_per_user"], df_p.loc["BP-LLM (+PaP, h=4)", "single_ue_us"]),
        ("PR-ETC L=2 scipy LS (K=26, CPU)", "Class-C", np.nan, l2_etc),
        ("PR-Greedy L=2 scipy LS (K=26, CPU)", "Class-C", np.nan, l2_prg),
    ]
    entries.sort(key=lambda r: float(r[3]))

    colors = {"Class-A": "#555555", "Class-B": "#1f77b4", "Class-C": "#2ca02c", "Class-D": "#d62728"}
    fig, ax = plt.subplots(figsize=(14.2, 6.9), dpi=180)

    ax.axvline(125.0, color="#666666", ls="--", lw=1.8, zorder=3)
    ax.annotate(
        "125-µs reference: one μ=3 slot\n(3GPP TS 38.211, 120 kHz SCS)",
        xy=(125.0, 0.7),
        xytext=(3500.0, 0.7),
        color="#333333", fontsize=8.2, fontweight="bold", va="center", ha="left",
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": "#888888", "alpha": 0.94},
    )

    y = np.arange(len(entries))
    h = 0.36
    for i, (_lbl, para, b_us, n1_us) in enumerate(entries):
        col = colors[para]
        ax.barh(i + h / 2, float(n1_us), height=h, color=col, alpha=0.92, edgecolor="#111111", lw=0.5, zorder=4)
        if not np.isnan(b_us) and float(b_us) > 0:
            ax.barh(i - h / 2, float(b_us), height=h, color=col, alpha=0.35, hatch="///", edgecolor=col, lw=0.7, zorder=4)
        txt = f"{n1_us / 1e3:.2f} ms" if n1_us >= 1e3 else f"{n1_us:.1f} µs"
        if not np.isnan(b_us) and float(b_us) > 0:
            b_txt = f"{b_us:.3f}" if b_us < 0.1 else f"{b_us:.1f}"
            txt = f"N=1: {txt}  (batch: {b_txt} µs)"
        else:
            txt = f"N=1: {txt}"
        ax.text(float(n1_us) * 1.18, i + 0.08, txt, va="center", ha="left", fontsize=7.7, fontweight="bold", color="#111111")

    leg = [
        Patch(facecolor="#555555", edgecolor="#111", label="Class A: Non-ML / Statistical"),
        Patch(facecolor="#1f77b4", edgecolor="#111", label="Class B: Classical ML / DL"),
        Patch(facecolor="#2ca02c", edgecolor="#111", label="Class C: RL / Online Bandits"),
        Patch(facecolor="#d62728", edgecolor="#111", label="Class D: LLM (BP-LLM)"),
        Patch(facecolor="#888888", alpha=0.92, edgecolor="#111", label="Single-UE latency (N=1)"),
        Patch(facecolor="#888888", alpha=0.35, hatch="///", edgecolor="#555", label="Batch-amortized time per UE"),
    ]
    ax.legend(handles=leg, loc="center right", bbox_to_anchor=(0.99, 0.64), fontsize=7.8, frameon=True)

    ax.set_xscale("log")
    ax.set_xlim(2e-3, 5.5e6)
    ax.set_yticks(y)
    ax.set_yticklabels([e[0] for e in entries], fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlabel("Per-UE inference/runtime (µs, log scale) — RTX 5060 Ti / CPU")
    ax.set_title(
        "Per-UE inference/runtime across all four paradigms: Single-UE latency (N=1) vs. batch-amortized time",
        fontsize=11.0, pad=10,
    )
    ax.grid(axis="x", which="both")

    fig.tight_layout()
    out = RES / "fig_s8_5_latency_spectrum.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved: {out}")


def main() -> None:
    _apply_style()
    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    scene = _load_o1_scene()
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    pr_dict = build_pr_dictionary(w64, n_grid=512)
    nv20 = cell_median_noise_var(ds.gain_db[ds.train_mask], 20.0)

    fig0_scenario_overview(ds, scene)
    fig1_rss_case_study(ds, w64, pr_dict, nv20)
    fig2_convergence_vs_k(ds, w64, pr_dict)
    fig3_loss_histograms()
    fig4_rx1_4paradigm_maps(ds, scene)
    fig5_latency_spectrum()


if __name__ == "__main__":
    main()
