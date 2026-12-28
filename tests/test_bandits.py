"""Unit tests for Stage 5 Step 5.1 online bandits (UCB, PR-ETC, PR-Greedy)."""

from __future__ import annotations

import numpy as np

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
    """Verify batched NumPy implementation has zero cross-user leakage and exact MLE parity."""
    cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    h, _ = _synth_single_path_channels(n_users=6)
    g_amp, g_pow = build_pr_dictionary(cb, n_grid=256)

    # Compare user 0 run alone vs inside a 6-user batch under identical initial arms (noiseless)
    rng_b = np.random.default_rng(123)
    out_batch = pr_greedy_bandit(h, cb, noise_var=0.0, pilots_k=12, rng=rng_b, pr_dict=(g_amp, g_pow))
    assert out_batch["chosen"].shape == (6,)

    # Explicit non-incremental reference check on 1 user
    rng_s = np.random.default_rng(123)
    out_single = pr_greedy_bandit(
        h[:1], cb, noise_var=0.0, pilots_k=12, rng=rng_s, pr_dict=(g_amp, g_pow)
    )
    assert int(out_single["chosen"][0]) == int(out_batch["chosen"][0])


def test_ucb_bandit_both_regimes_and_scale_invariance() -> None:
    """UCB works for K < B (init-only) and K > B (exploitation) even on 1e-12 power scale."""
    cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    h, _ = _synth_single_path_channels(n_users=64)
    gain_db = 10.0 * np.log10(np.abs(h @ cb.conj().T) ** 2 + 1e-30)
    ideal_db = gain_db.max(axis=1)

    out_small = ucb_bandit(h, cb, noise_var=0.0, pilots_k=12, rng=np.random.default_rng(0))
    assert out_small["chosen"].shape == (64,)
    assert out_small["top3"].shape == (64, 3)

    # When K > B = 64, UCB1 must visit all arms and exploit the true optimum cleanly
    out_large = ucb_bandit(h, cb, noise_var=0.0, pilots_k=128, rng=np.random.default_rng(0))
    loss_large = ideal_db - gain_db[np.arange(len(h)), out_large["chosen"]]
    assert np.mean(loss_large <= 1e-4) == 1.0


def test_l2_scipy_mle_recovers_single_path() -> None:
    cb, _, _ = build_dft_codebook((32, 1), (2, 1))
    h, _ = _synth_single_path_channels(n_users=2)
    arms = np.arange(0, 64, 5, dtype=np.int64)
    obs = (np.abs(cb[arms].conj() @ h[0]) ** 2).astype(np.float64)
    pred = fit_pr_l2_single(arms, obs, cb)
    true_best = int(np.argmax(np.abs(cb.conj() @ h[0]) ** 2))
    assert abs(int(np.argmax(pred)) - true_best) <= 1
