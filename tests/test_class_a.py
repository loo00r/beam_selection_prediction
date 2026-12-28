"""Unit tests for physical pilot noise model and Class A Step 3.1 baselines."""

from __future__ import annotations

import numpy as np
import pytest

from telecom.class_a import (
    LOCAL_OFFSETS_7,
    PROBES_8,
    best_of_probes,
    build_hierarchical_codebook,
    calibrate_greedy_crs,
    greedy_crs_rank,
    greedy_crs_search,
    hierarchical_search,
    noisy_exhaustive_search,
    probe_plus_local_search,
)
from telecom.codebook import build_dft_codebook
from telecom.dataset import load_benchmark_data
from telecom.pilots import cell_median_noise_var, measure_pilots


def test_cell_median_noise_var_exact() -> None:
    g = np.array([[-120.0, -100.0], [-110.0, -115.0], [-130.0, -125.0]], dtype=np.float32)
    # Row maxima: -100, -110, -125 -> median is -110 dB = 1e-11
    assert cell_median_noise_var(g, np.inf) == 0.0
    assert cell_median_noise_var(g, 10.0) == pytest.approx(1e-12, rel=1e-6)
    assert cell_median_noise_var(g, 0.0) == pytest.approx(1e-11, rel=1e-6)


def test_measure_pilots_noiseless_and_awgn_variance() -> None:
    w, _, _ = build_dft_codebook((32, 1), (2, 1))
    h_zero = np.zeros((2000, 32), dtype=np.complex64)
    nv = 1e-12
    p_noise = measure_pilots(h_zero, w, noise_var=nv, rng=np.random.default_rng(0))
    assert float(p_noise.mean()) == pytest.approx(nv, rel=0.03)


def test_step31_noiseless_and_probe_partition_invariants() -> None:
    ds = load_benchmark_data()
    w, _, _ = build_dft_codebook((32, 1), (2, 1))
    te = ds.test_mask
    h_te, b_te = ds.h[te], ds.best[te]

    # Exhaustive search at SNR = inf must match ideal DFT-64 labels 100%
    out_ex = noisy_exhaustive_search(h_te, w, noise_var=0.0)
    assert np.array_equal(out_ex["chosen"], b_te)

    # 8 probes + 7 local neighbors must partition 0..63 exactly without overlap
    blocks = [set([int(p)] + [int(p + o) for o in LOCAL_OFFSETS_7]) for p in PROBES_8]
    assert all(len(blk) == 8 for blk in blocks)
    assert set().union(*blocks) == set(range(64))

    # Noiseless local search must never be worse than best_of_probes
    g_te = ds.gain_db[te]
    out_p8 = best_of_probes(h_te, w, noise_var=0.0)
    out_p15 = probe_plus_local_search(h_te, w, noise_var=0.0)
    rows = np.arange(len(b_te))
    assert np.all(g_te[rows, out_p15["chosen"]] >= g_te[rows, out_p8["chosen"]] - 1e-5)


def test_hierarchical_codebooks_power_and_exact_steering_tree() -> None:
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    tree_deact = build_hierarchical_codebook(32, 64, method="deact", pa_limited=True)
    tree_bmw = build_hierarchical_codebook(32, 64, method="bmw_ss", pa_limited=True)

    assert [w.shape for w in tree_deact] == [(2, 32), (4, 32), (8, 32), (16, 32), (32, 32), (64, 32)]
    assert [w.shape for w in tree_bmw] == [(2, 32), (4, 32), (8, 32), (16, 32), (32, 32), (64, 32)]
    assert np.allclose(tree_deact[-1], w64)
    assert np.allclose(tree_bmw[-1], w64)

    # PA-limited constraints: max |w_n| <= 1/sqrt(32), BMW-SS keeps full power on even layers s=1,3
    max_elem = 1.0 / np.sqrt(32) + 1e-6
    for w_d, w_b in zip(tree_deact, tree_bmw, strict=True):
        assert float(np.max(np.abs(w_d))) <= max_elem
        assert float(np.max(np.abs(w_b))) <= max_elem
    assert np.allclose(np.sum(np.abs(tree_deact[0]) ** 2, axis=1), 2.0 / 32.0, atol=1e-5)
    assert np.allclose(np.sum(np.abs(tree_bmw[0]) ** 2, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.sum(np.abs(tree_bmw[2]) ** 2, axis=1), 1.0, atol=1e-5)

    # On ideal single-path DFT steering vectors, noiseless binary tree must recover 64/64 leaves
    for tree in (tree_deact, tree_bmw):
        out = hierarchical_search(w64, tree, noise_var=0.0, return_trace=True)
        assert out["layer_nodes"].shape == (64, 6)
        assert np.array_equal(out["chosen"], np.arange(64))


def test_greedy_crs_ranking_and_conformal_calibration() -> None:
    # Synthetic check: beam 2 covers 3 users, beam 0 covers remaining 1 user
    g_tr = np.array(
        [
            [-10.0, -5.0, 0.0],
            [-10.0, -5.0, -0.5],
            [-10.0, -5.0, -0.2],
            [0.0, -5.0, -10.0],
        ],
        dtype=np.float32,
    )
    ranking = greedy_crs_rank(g_tr, eps_db=1.0)
    assert list(ranking[:2]) == [2, 0]
    assert set(ranking) == {0, 1, 2}

    # On 9 cal users matching beam 2 and 1 matching beam 0:
    # delta=0.10 -> ceil(0.9 * 11) = 10 -> k_hat = 2; delta=0.20 -> ceil(0.8 * 11) = 9 -> k_hat = 1
    g_cal = np.vstack([np.repeat(g_tr[:1], 9, axis=0), g_tr[3:4]])
    sub_90, k_90, scores = calibrate_greedy_crs(ranking, g_cal, eps_db=1.0, delta=0.10)
    sub_80, k_80, _ = calibrate_greedy_crs(ranking, g_cal, eps_db=1.0, delta=0.20)
    assert k_90 == 2 and list(sub_90) == [2, 0]
    assert k_80 == 1 and list(sub_80) == [2]
    assert int(scores.max()) == 2

    # Real O1_28 sanity check: subset calibrated on cal must satisfy empirical cal coverage >= 1-delta
    ds = load_benchmark_data()
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    rank_o1 = greedy_crs_rank(ds.gain_db[ds.train_mask], eps_db=1.0)
    assert len(rank_o1) == 64 and len(set(rank_o1)) == 64
    sub_95, k_95, r_cal = calibrate_greedy_crs(
        rank_o1, ds.gain_db[ds.cal_mask], eps_db=1.0, delta=0.05
    )
    assert 1 <= k_95 < 64
    assert float(np.mean(r_cal <= k_95)) >= 0.95
    out = greedy_crs_search(ds.h[ds.test_mask], w64, sub_95, noise_var=0.0)
    assert set(out["chosen"]).issubset(set(sub_95))
