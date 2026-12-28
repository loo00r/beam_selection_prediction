"""Physics and alignment tests for DeepMIMO v4 loader and DFT codebook."""

from __future__ import annotations

import deepmimo as dm
import numpy as np

from telecom.codebook import beam_angles_deg, build_dft_codebook, compute_beam_gains
from telecom.o1_loader import resolve_txrx_sets


def test_ula_64_codebook_unit_norm_and_exact_steering_alignment() -> None:
    codebook, u_y, u_z = build_dft_codebook(antenna_shape=(64, 1), oversampling=(2, 1))
    assert codebook.shape == (128, 64)
    assert len(u_y) == 128 and len(u_z) == 1
    assert np.allclose(np.linalg.norm(codebook, axis=1), 1.0, atol=1e-6)

    idx = 90
    phi_deg = float(beam_angles_deg(u_y)[idx])
    sv = dm.steering_vec(np.array([64, 1]), phi=phi_deg, theta=0.0, spacing=0.5).reshape(-1)
    gains = np.abs(codebook.conj() @ sv) ** 2
    assert int(np.argmax(gains)) == idx
    assert np.isclose(gains[idx], 1.0, atol=1e-5)


def test_upa_2d_codebook_exact_steering_alignment() -> None:
    codebook, u_y, u_z = build_dft_codebook(antenna_shape=(8, 4), oversampling=(2, 2))
    iz, iy = 5, 11
    sin_el = float(u_z[iz])
    sin_phi = float(u_y[iy]) / np.sqrt(1.0 - sin_el**2)
    sv = dm.steering_vec(
        np.array([8, 4]),
        phi=float(np.rad2deg(np.arcsin(sin_phi))),
        theta=float(np.rad2deg(np.arcsin(sin_el))),
        spacing=0.5,
    ).reshape(-1)
    gains = np.abs(codebook.conj() @ sv) ** 2
    expected_idx = iz * len(u_y) + iy
    assert int(np.argmax(gains)) == expected_idx
    assert np.isclose(gains[expected_idx], 1.0, atol=1e-5)


def test_physical_bounds_dft_leq_egc_leq_mrt() -> None:
    rng = np.random.default_rng(0)
    h = (rng.standard_normal((128, 64)) + 1j * rng.standard_normal((128, 64))).astype(np.complex64)
    codebook, _, _ = build_dft_codebook((64, 1), (2, 1))
    gains = compute_beam_gains(h, codebook)
    assert np.all(gains.best_gain_db <= gains.egc_gain_db + 1e-4)
    assert np.all(gains.egc_gain_db <= gains.mrt_gain_db + 1e-4)


def test_o1_28_txrx_name_resolution() -> None:
    mapping = resolve_txrx_sets("o1_28")
    assert mapping["RX_1"] == 0 and mapping["RX_2"] == 1 and mapping["RX_3"] == 2
    assert mapping["TX_3"] == 4 and mapping["TX_1"] == 5 and mapping["TX_2"] == 8
