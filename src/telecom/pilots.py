"""Shared physical AWGN pilot measurement model for all 4 paradigms (cell_median SNR)."""

from __future__ import annotations

import numpy as np


def cell_median_noise_var(train_gain_db: np.ndarray, snr_db: float) -> float:
    """Compute fixed BS noise variance sigma_n^2 from train median ideal post-BF gain.

    For snr_db = +inf (noiseless), returns 0.0.
    Computed strictly on train_gain_db to prevent any test leakage.
    """
    if np.isinf(snr_db) and snr_db > 0:
        return 0.0
    p_ref = float(np.median(10.0 ** (np.max(train_gain_db, axis=1).astype(np.float64) / 10.0)))
    return p_ref / (10.0 ** (float(snr_db) / 10.0))


def measure_pilots(
    h: np.ndarray,
    beams: np.ndarray,
    noise_var: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulate noisy narrowband pilot powers |w_k^H h + n_k|^2 for n_k ~ CN(0, noise_var).

    Parameters
    ----------
    h : (N, M) complex array
        User channels.
    beams : (K, M) complex array
        Unit-norm probing beam vectors (row-wise).
    noise_var : float
        Complex AWGN variance sigma_n^2 (0.0 for noiseless).
    rng : numpy Generator, optional
        Random generator used when noise_var > 0.
    """
    y = np.asarray(h, dtype=np.complex64) @ np.asarray(beams, dtype=np.complex64).conj().T
    if noise_var > 0.0:
        gen = rng if rng is not None else np.random.default_rng()
        std = float(np.sqrt(noise_var / 2.0))
        noise = (
            gen.standard_normal(y.shape, dtype=np.float32)
            + 1j * gen.standard_normal(y.shape, dtype=np.float32)
        ) * np.float32(std)
        y = y + noise
    return (y.real.astype(np.float64) ** 2 + y.imag.astype(np.float64) ** 2)
