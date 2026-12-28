"""Reproducible Stage 5 Step 5.1 benchmark: online UCB, PR-ETC, PR-Greedy (arXiv:2510.18299v1).

Evaluates strictly online per-user bandits (zero offline training) on the canonical O1_28
TX_3 -> RX_1 tile_split test set (N=4 242, test_core=2 654) across cell_median SNR in
{inf, 20, 10, 0} dB and pilot budgets K in {8, 12, 16, 26}.

Outputs:
  - results/stage5_step51_bandits.csv      (unified Z1..Z4 metrics table)
  - results/stage5_step51_latency.csv      (batched vs true single-UE N=1 & L=2 scipy MLE timing)
  - results/stage5_step51_zones.csv        (spatial breakdown incl. near-BS red wedge)
  - results/stage5_step51_losses_20db.npz  (per-user 20 dB loss vectors for RX_1 city map & CDF)

Run from repo root:
    .venv/bin/python benchmarks/stage5_step51_bandits.py
"""

from __future__ import annotations

import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from telecom import build_dft_codebook, evaluate_model, load_benchmark_data
from telecom.bandits import (
    _pull_arms,
    _sample_distinct_arms,
    build_pr_dictionary,
    fit_pr_l2_single,
    pr_etc_bandit,
    pr_greedy_bandit,
    ucb_bandit,
)
from telecom.pilots import cell_median_noise_var

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

SNR_LIST: list[tuple[str, float]] = [
    ("SNR=inf", float("inf")),
    ("SNR=20dB", 20.0),
    ("SNR=10dB", 10.0),
    ("SNR=0dB", 0.0),
]
K_LIST = [8, 12, 16, 26]
SEED = 42


def _make_seeded_call(fn, **kwargs):
    def _call():
        return fn(**kwargs, rng=np.random.default_rng(SEED))

    return _call


def _zone_masks(pos: np.ndarray) -> list[tuple[str, np.ndarray]]:
    y = pos[:, 1]
    return [
        ("All test", np.ones(len(y), dtype=bool)),
        ("South (<430)", y < 430.0),
        ("NearBS (430-550)", (y >= 430.0) & (y <= 550.0)),
        ("Wedge (480-510)", (y >= 480.0) & (y <= 510.0)),
        ("MidN (550-700)", (y > 550.0) & (y <= 700.0)),
        ("FarN (>700)", y > 700.0),
    ]


def _benchmark_single_ue_latency(
    h_test: np.ndarray,
    cb: np.ndarray,
    noise_var: float,
    pr_dict: tuple[np.ndarray, np.ndarray],
) -> pd.DataFrame:
    """Measure true N=1 online real-time per-user latency (us/UE), incl. L=2 scipy MLE."""
    rows = []
    n_l1 = 100
    for k in [8, 12, 16, 26]:
        for name, fn in [
            ("UCB (N=1)", partial(ucb_bandit, codebook=cb, noise_var=noise_var, pilots_k=k)),
            (
                "PR-ETC L=1 VarPro (N=1)",
                partial(
                    pr_etc_bandit,
                    codebook=cb,
                    noise_var=noise_var,
                    pilots_k=k,
                    loss="power",
                    pr_dict=pr_dict,
                ),
            ),
            (
                "PR-Greedy L=1 VarPro (N=1)",
                partial(
                    pr_greedy_bandit,
                    codebook=cb,
                    noise_var=noise_var,
                    pilots_k=k,
                    loss="power",
                    pr_dict=pr_dict,
                ),
            ),
            (
                "PR-Greedy amp L=1 VarPro (N=1)",
                partial(
                    pr_greedy_bandit,
                    codebook=cb,
                    noise_var=noise_var,
                    pilots_k=k,
                    loss="amplitude",
                    pr_dict=pr_dict,
                ),
            ),
        ]:
            rng = np.random.default_rng(SEED)
            # Warmup
            _ = fn(h_test[0:1], rng=rng)
            t0 = time.perf_counter_ns()
            for i in range(n_l1):
                _ = fn(h_test[i : i + 1], rng=rng)
            us = (time.perf_counter_ns() - t0) / n_l1 / 1e3
            rows.append({"method": name, "pilots_k": k, "n_eval": n_l1, "single_ue_us": round(us, 2)})

    # L=2 scipy nonlinear least-squares MLE ablation (proves per-step nonlinear MLE bottleneck)
    for k in [12, 26]:
        n_etc2 = 40
        rng = np.random.default_rng(SEED)
        t0 = time.perf_counter_ns()
        for i in range(n_etc2):
            arms = _sample_distinct_arms(1, len(cb), k, rng)[0]
            obs = _pull_arms(h_test[i : i + 1], cb, arms[None, :], noise_var, rng)[0]
            _ = fit_pr_l2_single(arms, obs, cb, pr_dict=pr_dict)
        us_etc2 = (time.perf_counter_ns() - t0) / n_etc2 / 1e3
        rows.append(
            {
                "method": "PR-ETC L=2 scipy MLE (N=1)",
                "pilots_k": k,
                "n_eval": n_etc2,
                "single_ue_us": round(us_etc2, 2),
            }
        )

        n_gr2 = 12
        rng = np.random.default_rng(SEED)
        t0 = time.perf_counter_ns()
        for i in range(n_gr2):
            arms_list = list(_sample_distinct_arms(1, len(cb), 2, rng)[0])
            obs_list = list(
                _pull_arms(h_test[i : i + 1], cb, np.array(arms_list)[None, :], noise_var, rng)[0]
            )
            for _ in range(2, k):
                pred = fit_pr_l2_single(
                    np.asarray(arms_list, dtype=np.int64),
                    np.asarray(obs_list, dtype=np.float64),
                    cb,
                    pr_dict=pr_dict,
                )
                a_next = int(np.argmax(pred))
                r_next = float(
                    _pull_arms(h_test[i : i + 1], cb, np.array([a_next]), noise_var, rng)[0]
                )
                arms_list.append(a_next)
                obs_list.append(r_next)
            _ = fit_pr_l2_single(
                np.asarray(arms_list, dtype=np.int64),
                np.asarray(obs_list, dtype=np.float64),
                cb,
                pr_dict=pr_dict,
            )
        us_gr2 = (time.perf_counter_ns() - t0) / n_gr2 / 1e3
        rows.append(
            {
                "method": "PR-Greedy L=2 scipy MLE (N=1)",
                "pilots_k": k,
                "n_eval": n_gr2,
                "single_ue_us": round(us_gr2, 2),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    data = load_benchmark_data()
    cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    pr_dict = build_pr_dictionary(cb, n_grid=512)

    train_gain_db = data.gain_db[data.train_mask]
    h_test = data.h[data.test_mask]
    gain_test = data.gain_db[data.test_mask]
    best_test = data.best[data.test_mask]
    pos_test = data.pos[data.test_mask]
    core_mask = data.test_core_mask[data.test_mask]
    ideal_test = gain_test.max(axis=1)

    rows = []
    zone_rows = []
    losses_20db: dict[str, np.ndarray] = {}

    for snr_tag, snr_db in SNR_LIST:
        nv = cell_median_noise_var(train_gain_db, snr_db)

        for k in K_LIST:
            specs = [
                (
                    f"UCB (K={k})",
                    partial(ucb_bandit, h=h_test, codebook=cb, noise_var=nv, pilots_k=k),
                ),
                (
                    f"PR-ETC (K={k})",
                    partial(
                        pr_etc_bandit,
                        h=h_test,
                        codebook=cb,
                        noise_var=nv,
                        pilots_k=k,
                        loss="power",
                        pr_dict=pr_dict,
                    ),
                ),
                (
                    f"PR-Greedy (K={k})",
                    partial(
                        pr_greedy_bandit,
                        h=h_test,
                        codebook=cb,
                        noise_var=nv,
                        pilots_k=k,
                        loss="power",
                        pr_dict=pr_dict,
                    ),
                ),
                (
                    f"PR-Greedy amp (K={k})",
                    partial(
                        pr_greedy_bandit,
                        h=h_test,
                        codebook=cb,
                        noise_var=nv,
                        pilots_k=k,
                        loss="amplitude",
                        pr_dict=pr_dict,
                    ),
                ),
            ]

            for name, fn in specs:
                call = _make_seeded_call(fn)
                row = evaluate_model(
                    name=name,
                    paradigm="Class-C (Bandit)",
                    predict_fn=call,
                    gain_db=gain_test,
                    best=best_test,
                    pilots_k=float(k),
                    core_mask=core_mask,
                    device="cpu",
                    n_params=0,
                    train_time_s=0.0,
                    n_warmup=2,
                    n_repeats=5,
                    tag=snr_tag,
                )
                rows.append(row)

                # Spatial breakdown at 20 dB and 10 dB (and save 20 dB per-user losses)
                if snr_tag in {"SNR=20dB", "SNR=10dB"}:
                    pred = call()
                    loss_u = ideal_test - gain_test[np.arange(len(h_test)), pred["chosen"]]
                    if snr_tag == "SNR=20dB" and k in {12, 26}:
                        key = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "").replace("-", "_")
                        losses_20db[key] = loss_u.astype(np.float32)
                    for z_lbl, z_mask in _zone_masks(pos_test):
                        lz = loss_u[z_mask]
                        zone_rows.append(
                            {
                                "condition": snr_tag,
                                "model": name,
                                "pilots_k": k,
                                "zone": z_lbl,
                                "n_ue": int(z_mask.sum()),
                                "within_1db": float(np.mean(lz <= 1.0)),
                                "mean_loss_db": float(np.mean(lz)),
                            }
                        )

        # Diagnostic UCB beyond codebook size (K=128 = 2*B) to show true UCB1 exploitation regime
        if snr_tag != "SNR=inf":
            ucb128_call = _make_seeded_call(
                partial(ucb_bandit, h=h_test, codebook=cb, noise_var=nv, pilots_k=128)
            )
            rows.append(
                evaluate_model(
                    name="UCB (K=128, diag 2B)",
                    paradigm="Class-C (Bandit)",
                    predict_fn=ucb128_call,
                    gain_db=gain_test,
                    best=best_test,
                    pilots_k=128.0,
                    core_mask=core_mask,
                    device="cpu",
                    n_params=0,
                    train_time_s=0.0,
                    n_warmup=1,
                    n_repeats=3,
                    tag=snr_tag,
                )
            )

    df_main = pd.DataFrame(rows)
    df_zones = pd.DataFrame(zone_rows)
    nv_20 = cell_median_noise_var(train_gain_db, 20.0)
    df_lat = _benchmark_single_ue_latency(h_test, cb, nv_20, pr_dict)

    df_main.to_csv(RES / "stage5_step51_bandits.csv", index=False)
    df_zones.to_csv(RES / "stage5_step51_zones.csv", index=False)
    df_lat.to_csv(RES / "stage5_step51_latency.csv", index=False)
    np.savez_compressed(RES / "stage5_step51_losses_20db.npz", **losses_20db)

    print("=== Stage 5 Step 5.1: Main Online Bandits Table (test N=4242, core N=2654) ===")
    cols = [
        "condition",
        "model",
        "pilots_k",
        "top1_acc",
        "within_1db",
        "mean_loss_db",
        "core_within_1db",
        "latency_us_per_user",
    ]
    print(df_main[cols].to_string(index=False))

    print("\n=== Red Wedge (480<=y<=510, N=840) vs FarN (y>700) at SNR=20dB and 10dB ===")
    piv = df_zones[df_zones["zone"].isin(["All test", "Wedge (480-510)", "FarN (>700)"])].pivot(
        index=["condition", "model"], columns="zone", values=["within_1db", "mean_loss_db"]
    )
    print(piv.round(3).to_string())

    print("\n=== Real Single-UE (N=1) Online Latency Audit (SNR=20dB, CPU) ===")
    print(df_lat.to_string(index=False))


if __name__ == "__main__":
    main()
