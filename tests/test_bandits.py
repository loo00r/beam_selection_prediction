"""Unit tests for Stage 5 Step 5.1 online bandits (UCB, PR-ETC, PR-Greedy)."""

from __future__ import annotations

import numpy as np
import pytest

from telecom.bandits import (
    build_pr_dictionary,
    fit_pr_l2_single,
    pr_etc_bandit,
    pr_greedy_bandit,
    ucb_bandit,
)
from telecom.codebook import build_dft_codebook


def _synth_single_path_channels(n_ant: int = 32, n_users: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Create exact 1-path ULA steering channels at diverse angles across u in [-0.95, 0.95]."""
    u_true = np.linspace(-0.95, 0.95, n_users)
    n = np.arange(n_ant, dtype=np.float64)
    phases = np.exp(1j * np.linspace(0.0, 2.0 * np.pi, n_users, endpoint=False))
    h = (phases[:, None] * np.exp(1j * np.pi * np.outer(u_true, n)) / np.sqrt(n_ant)) * 1e-5
    return h.astype(np.complex64), u_true


def test_pr_dictionary_no_aliasing_and_exact_square() -> None:
    """Guard against Python 3.14 + NumPy 2.2 temp-elision aliasing between g_amp and g_pow."""
    cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    g_amp, g_pow = build_pr_dictionary(cb, n_grid=256)
    assert not np.shares_memory(g_amp, g_pow)
    assert np.allclose(g_pow, np.square(g_amp))
    assert float(np.max(g_amp)) > 0.99
    assert float(np.mean(g_amp > g_pow)) > 0.9


def test_pr_bandits_recover_noiseless_single_path() -> None:
    cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    h, _ = _synth_single_path_channels()
    gain_db = 10.0 * np.log10(np.abs(h @ cb.conj().T) ** 2 + 1e-30)
    ideal_db = gain_db.max(axis=1)

    for loss in ("power", "amplitude"):
        out_etc = pr_etc_bandit(
            h, cb, noise_var=0.0, pilots_k=12, loss=loss, rng=np.random.default_rng(7)
        )
        loss_etc = ideal_db - gain_db[np.arange(len(h)), out_etc["chosen"]]
        assert np.mean(loss_etc <= 1.0) == 1.0

        out_gr = pr_greedy_bandit(
            h, cb, noise_var=0.0, pilots_k=12, loss=loss, rng=np.random.default_rng(7)
        )
        loss_gr = ideal_db - gain_db[np.arange(len(h)), out_gr["chosen"]]
        min_expected = 1.0 if loss == "amplitude" else 0.9
        assert np.mean(loss_gr <= 1.0) >= min_expected
        assert out_gr["top3"].shape == (len(h), 3)


def test_pr_greedy_matches_scalar_per_user_exactly() -> None:
    """Verify batched NumPy implementation has zero cross-user leakage and exact parity."""
    cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    h, _ = _synth_single_path_channels(n_users=6)
    g_amp, g_pow = build_pr_dictionary(cb, n_grid=512)

    out_batch = pr_greedy_bandit(
        h, cb, noise_var=0.0, pilots_k=12, rng=np.random.default_rng(123), pr_dict=(g_amp, g_pow)
    )
    out_single = pr_greedy_bandit(
        h[:1], cb, noise_var=0.0, pilots_k=12, rng=np.random.default_rng(123), pr_dict=(g_amp, g_pow)
    )
    assert int(out_single["chosen"][0]) == int(out_batch["chosen"][0])


def test_pr_greedy_noisy_beats_ucb_and_tracks_repeat_vs_bai_tradeoff() -> None:
    """Under realistic 20 dB complex AWGN, PR-Greedy beats UCB and repeat lowers step regret."""
    cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    h, _ = _synth_single_path_channels(n_users=64)
    gain_db = 10.0 * np.log10(np.abs(h @ cb.conj().T) ** 2 + 1e-30)
    ideal_db = gain_db.max(axis=1)
    # 20 dB post-BF SNR: ideal peak power is 1e-10 -> noise_var = 1e-12
    nv = 1e-12
    rows = np.arange(len(h))

    out_ucb = ucb_bandit(h, cb, noise_var=nv, pilots_k=12, rng=np.random.default_rng(11))
    out_rep = pr_greedy_bandit(
        h, cb, noise_var=nv, pilots_k=12, loss="amplitude", allow_repeat=True,
        rng=np.random.default_rng(11), return_history=True,
    )
    out_bai = pr_greedy_bandit(
        h, cb, noise_var=nv, pilots_k=12, loss="amplitude", allow_repeat=False,
        rng=np.random.default_rng(11), return_history=True,
    )

    acc_ucb = float(np.mean((ideal_db - gain_db[rows, out_ucb["chosen"]]) <= 1.0))
    acc_rep = float(np.mean((ideal_db - gain_db[rows, out_rep["chosen"]]) <= 1.0))
    acc_bai = float(np.mean((ideal_db - gain_db[rows, out_bai["chosen"]]) <= 1.0))
    assert acc_rep > acc_ucb + 0.3
    assert acc_bai >= acc_rep - 0.05

    # BAI visits 12 unique arms per user; repeat policy has lower in-flight average step loss
    uniq_bai = np.mean([len(set(a)) for a in out_bai["arms"]])
    step_rep = float(np.mean(ideal_db[:, None] - gain_db[rows[:, None], out_rep["arms"]]))
    step_bai = float(np.mean(ideal_db[:, None] - gain_db[rows[:, None], out_bai["arms"]]))
    assert uniq_bai == 12.0
    assert step_rep < step_bai

    # Guard against >64 KB Python 3.14 + NumPy 2.2 temp elision on pulled mask (1200*64 > 64 KB)
    h_big = np.repeat(h[:10], 120, axis=0)
    out_big = pr_greedy_bandit(
        h_big, cb, noise_var=0.0, pilots_k=8, loss="amplitude", allow_repeat=False,
        rng=np.random.default_rng(11), return_history=True,
    )
    assert all(len(set(a)) == 8 for a in out_big["arms"][:20])


def test_ucb_bandit_small_k_top3_omitted_and_large_k_scale_invariance() -> None:
    """UCB omits top3 when K < 3 and exploits cleanly for K > B on 1e-12 power scale."""
    cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    h, _ = _synth_single_path_channels(n_users=64)
    gain_db = 10.0 * np.log10(np.abs(h @ cb.conj().T) ** 2 + 1e-30)
    ideal_db = gain_db.max(axis=1)

    for k in (1, 2):
        out_tiny = ucb_bandit(h[:4], cb, noise_var=0.0, pilots_k=k, rng=np.random.default_rng(0))
        assert out_tiny["chosen"].shape == (4,)
        assert "top3" not in out_tiny

    out_small = ucb_bandit(h, cb, noise_var=0.0, pilots_k=12, rng=np.random.default_rng(0))
    assert out_small["top3"].shape == (64, 3)

    out_large = ucb_bandit(h, cb, noise_var=0.0, pilots_k=128, rng=np.random.default_rng(0))
    loss_large = ideal_db - gain_db[np.arange(len(h)), out_large["chosen"]]
    assert np.mean(loss_large <= 1e-4) == 1.0


def test_pr_etc_continuous_sampling_policy_across_k_eq_b_to_b_plus_1() -> None:
    """With replace=False, K=65 still covers all 64 arms instead of dropping to ~41."""
    cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    h, _ = _synth_single_path_channels(n_users=8)

    out_no_rep = pr_etc_bandit(
        h, cb, noise_var=0.0, pilots_k=65, replace=False,
        rng=np.random.default_rng(5), return_history=True,
    )
    assert all(len(set(a)) == 64 for a in out_no_rep["arms"])

    out_iid = pr_etc_bandit(
        h, cb, noise_var=0.0, pilots_k=65, replace=True,
        rng=np.random.default_rng(5), return_history=True,
    )
    assert np.mean([len(set(a)) for a in out_iid["arms"]]) < 55.0


def test_l2_scipy_ls_custom_pr_dict_grid_and_min_obs_validation() -> None:
    """fit_pr_l2_single derives u_grid from pr_dict shape and rejects < 5 observations."""
    cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    h, _ = _synth_single_path_channels(n_users=2)
    pr_1024 = build_pr_dictionary(cb, n_grid=1024)

    arms = np.arange(0, 64, 5, dtype=np.int64)
    obs = (np.abs(cb[arms].conj() @ h[0]) ** 2).astype(np.float64)
    # Must work cleanly even when caller keeps default n_grid=512 with 1024-col pr_dict
    pred = fit_pr_l2_single(arms, obs, cb, pr_dict=pr_1024)
    true_best = int(np.argmax(np.abs(cb.conj() @ h[0]) ** 2))
    assert abs(int(np.argmax(pred)) - true_best) <= 1

    with pytest.raises(ValueError, match=">= 5"):
        fit_pr_l2_single(arms[:4], obs[:4], cb, pr_dict=pr_1024)
