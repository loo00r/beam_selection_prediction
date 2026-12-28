"""Unit tests for Stage 7 shared degradation utilities and exact Pareto-front filter."""

from __future__ import annotations

import numpy as np
import pytest

from telecom.codebook import build_dft_codebook
from telecom.shift_eval import (
    apply_phase_impairment,
    build_axis_trajectories,
    extract_shift_trajectory_features,
    pareto_front_mask,
)


def test_phase_impairment_unit_magnitude_and_zero_sigma_identity() -> None:
    rng = np.random.default_rng(0)
    h = (rng.standard_normal((100, 32)) + 1j * rng.standard_normal((100, 32))).astype(np.complex64)

    h0 = apply_phase_impairment(h, sigma_deg=0.0, rng=np.random.default_rng(1))
    assert np.array_equal(h0, h)
    assert h0 is not h

    h15 = apply_phase_impairment(h, sigma_deg=15.0, rng=np.random.default_rng(1))
    # Constant-modulus phase rotation preserves per-element |h| and total channel norm
    assert np.allclose(np.abs(h15), np.abs(h), atol=1e-5)
    # Coherent beamforming gain on aligned steering vector drops ~exp(-sigma_rad^2)
    a = np.ones((1, 32), dtype=np.complex64) / np.sqrt(32.0)
    gains = []
    for s in range(200):
        a_imp = apply_phase_impairment(a, sigma_deg=15.0, rng=np.random.default_rng(s))
        gains.append(float(np.abs(np.vdot(a[0], a_imp[0])) ** 2))
    expected = float(np.exp(-(np.deg2rad(15.0) ** 2)))
    assert abs(np.mean(gains) - expected) < 0.02


def test_axis_trajectories_x_and_y_and_feature_shapes() -> None:
    # Small 15 x 15 1 m grid
    xs, ys = np.meshgrid(np.arange(15, dtype=np.float32), np.arange(15, dtype=np.float32), indexing="ij")
    pos = np.stack([xs.ravel(), ys.ravel()], axis=1)

    ty = build_axis_trajectories(pos, seq_len=8, pred_len=4, speed_ms=10.0, axis="y")
    tx = build_axis_trajectories(pos, seq_len=8, pred_len=4, speed_ms=10.0, axis="x")
    # 15 lines * (15 - 11) starts * 2 directions = 120
    assert ty.shape == (120, 12)
    assert tx.shape == (120, 12)
    # Along y: constant x, |dy| == 1 m/step; along x: constant y, |dx| == 1 m/step
    assert np.all(pos[ty[:, 0], 0] == pos[ty[:, -1], 0])
    assert np.all(np.abs(np.diff(pos[ty, 1], axis=1)) == 1.0)
    assert np.all(pos[tx[:, 0], 1] == pos[tx[:, -1], 1])
    assert np.all(np.abs(np.diff(pos[tx, 0], axis=1)) == 1.0)

    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    h = np.ones((len(pos), 32), dtype=np.complex64)
    feats, last_b = extract_shift_trajectory_features(h, w64, tx, seq_len=8, noise_var=0.0)
    assert feats.shape == (120, 8, 8)
    assert last_b.shape == (120,)


def test_pareto_front_mask_exact_dominance() -> None:
    # Minimize [cost, loss]
    pts = np.array(
        [
            [8.0, 2.0],   # 0: Pareto (low cost)
            [12.0, 0.7],  # 1: Pareto (mid cost, best loss)
            [12.0, 3.5],  # 2: Dominated by 1 (and by 0? no, cost>8 & loss>2 -> dominated by BOTH 0 and 1)
            [26.0, 3.8],  # 3: Dominated by 0 and 1
            [64.0, 1.4],  # 4: Dominated by 1
            [0.0, 5.3],   # 5: Pareto (zero cost)
        ],
        dtype=np.float64,
    )
    mask = pareto_front_mask(pts)
    assert mask.tolist() == [True, True, False, False, False, True]

    with pytest.raises(ValueError):
        pareto_front_mask(np.empty((0, 2)))
