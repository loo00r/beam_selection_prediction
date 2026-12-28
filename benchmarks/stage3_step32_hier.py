"""Reproducible Stage 3 (Class A — Step 3.2: 2-branch Hierarchical Search, K=12).

Evaluates DEACT vs BMW-SS (Xiao et al., IEEE TWC 2016) across cell_median SNR,
logs per-layer tree survival rates (L1..L6), and plots beam patterns by tree level.

Run from repo root:
    .venv/bin/python benchmarks/stage3_step32_hier.py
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

from telecom import evaluate_model, load_benchmark_data
from telecom.class_a import build_hierarchical_codebook, hierarchical_search
from telecom.pilots import cell_median_noise_var

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "results" / "stage3_step32_hier.csv"
OUT_FIG = ROOT / "results" / "stage3_hier_patterns.png"
SNR_GRID = (np.inf, 20.0, 10.0, 0.0)


def plot_layer_patterns(
    tree_deact: list[np.ndarray],
    tree_bmw: list[np.ndarray],
    save_path: Path,
) -> None:
    """Plot array factor |w^H a(u)|^2 (dB rel. to 32-ant pencil beam) for layers 1..5."""
    u = np.linspace(-1.0, 1.0, 1601)
    n_ant = tree_deact[0].shape[1]
    a_mat = np.exp(1j * np.pi * np.outer(np.arange(n_ant), u)) / np.sqrt(n_ant)

    fig, axes = plt.subplots(5, 2, figsize=(11, 10), sharex=True, sharey=True)
    for s_idx in range(5):
        nb = 2 ** (s_idx + 1)
        for col, (title, tree) in enumerate((("DEACT (PA-limited)", tree_deact),
                                             ("BMW-SS (PA-limited)", tree_bmw))):
            ax = axes[s_idx, col]
            w_s = tree[s_idx]
            p_db = 10.0 * np.log10(np.abs(w_s.conj() @ a_mat) ** 2 + 1e-12)
            # Show all beams for layers 1..3, every 2nd/4th for layers 4..5 for clarity
            step = 1 if nb <= 8 else (2 if nb == 16 else 4)
            for k in range(0, nb, step):
                ax.plot(u, p_db[k], lw=1.1, alpha=0.85)
            tx_db = 10.0 * np.log10(float(np.sum(np.abs(w_s[0]) ** 2)))
            ax.axhline(-10.0 * np.log10(n_ant / nb), ls="--", c="black", lw=0.8, alpha=0.6)
            ax.set_ylim(-32, 2)
            ax.grid(True, alpha=0.25)
            if s_idx == 0:
                ax.set_title(title, fontsize=11)
            if col == 0:
                ax.set_ylabel(f"L{s_idx + 1} ({nb} beams)\nGain (dB)", fontsize=9)
            ax.text(
                0.02, 0.08, f"TX pow: {tx_db:+.1f} dB", transform=ax.transAxes,
                fontsize=8, bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.8},
            )
    axes[-1, 0].set_xlabel("Spatial frequency u = sin(phi)")
    axes[-1, 1].set_xlabel("Spatial frequency u = sin(phi)")
    fig.suptitle(
        "Hierarchical Wide-Beam Patterns (ULA 32x1): DEACT vs BMW-SS (dashed = ideal flat gain)",
        fontsize=11,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def layer_survival_rates(
    layer_nodes: np.ndarray,
    gain_db: np.ndarray,
    best: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Compute per-layer survival: (1) subtree contains exact best, (2) contains a <=1 dB beam."""
    ideal = gain_db.max(axis=1)
    n_layers = layer_nodes.shape[1]
    exact_surv, one_db_surv = [], []
    for s in range(n_layers):
        span = 2 ** (n_layers - 1 - s)
        exact_surv.append(float(np.mean(layer_nodes[:, s] == (best // span))))
        lo = layer_nodes[:, s] * span
        # Max gain achievable inside chosen subtree
        idx = lo[:, None] + np.arange(span)[None, :]
        sub_max = np.max(np.take_along_axis(gain_db, idx, axis=1), axis=1)
        one_db_surv.append(float(np.mean((ideal - sub_max) <= 1.0)))
    return exact_surv, one_db_surv


def main() -> None:
    ds = load_benchmark_data(split_mode="tile", tile_m=30.0, seed=0, core_dist_m=5.0)
    tr, te = ds.train_mask, ds.test_mask
    core_rel = ds.test_core_mask[te]
    h_te, g_te, b_te = ds.h[te], ds.gain_db[te], ds.best[te]

    tree_deact = build_hierarchical_codebook(32, 64, method="deact", pa_limited=True)
    tree_deact_un = build_hierarchical_codebook(32, 64, method="deact", pa_limited=False)
    tree_bmw = build_hierarchical_codebook(32, 64, method="bmw_ss", pa_limited=True)
    tree_bmw_un = build_hierarchical_codebook(32, 64, method="bmw_ss", pa_limited=False)

    plot_layer_patterns(tree_deact, tree_bmw, OUT_FIG)

    variants = [
        ("Hier DEACT (PA-limited)", tree_deact),
        ("Hier BMW-SS (PA-limited)", tree_bmw),
        ("Hier DEACT (unit-norm)", tree_deact_un),
        ("Hier BMW-SS (unit-norm)", tree_bmw_un),
    ]

    rows = []
    print("Per-layer subtree survival (contains a <=1 dB beam: L1 -> L2 -> L3 -> L4 -> L5 -> L6):")
    for snr_db in SNR_GRID:
        nv = cell_median_noise_var(ds.gain_db[tr], snr_db)
        tag = "SNR=inf" if np.isinf(snr_db) else f"SNR={int(snr_db)}dB"
        for name, tree in variants:
            trace_out = hierarchical_search(
                h_te, tree, noise_var=nv, rng=np.random.default_rng(0), return_trace=True
            )
            _, surv_1db = layer_survival_rates(trace_out["layer_nodes"], g_te, b_te)
            if "PA-limited" in name:
                s_str = " -> ".join(f"{v * 100:5.1f}%" for v in surv_1db)
                print(f"  {tag:8s} | {name:26s} | {s_str}")

            rows.append(
                evaluate_model(
                    name=name,
                    paradigm="Class-A",
                    predict_fn=lambda t=tree, v=nv: hierarchical_search(
                        h_te, t, v, rng=np.random.default_rng(0)
                    ),
                    bench_fn=lambda t=tree, v=nv: hierarchical_search(
                        h_te, t, v, rng=np.random.default_rng(1)
                    ),
                    gain_db=g_te,
                    best=b_te,
                    pilots_k=12,
                    core_mask=core_rel,
                    device="cpu",
                    n_warmup=3,
                    n_repeats=15,
                    tag=tag,
                )
            )

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    cols = [
        "condition", "model", "pilots_k", "top1_acc", "within_1db",
        "mean_loss_db", "p90_loss_db", "core_within_1db", "core_mean_loss_db",
        "latency_us_per_user",
    ]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 220)
    print("\n" + df[cols].to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")
    print(f"Saved: {OUT_FIG}")


if __name__ == "__main__":
    main()
