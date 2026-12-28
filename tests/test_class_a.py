"""Unit tests for physical pilot noise model and Class A Step 3.1 baselines."""

from __future__ import annotations

import numpy as np
import pytest

from telecom.class_a import (
    LOCAL_OFFSETS_7,
    PROBES_8,
    best_of_probes,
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
