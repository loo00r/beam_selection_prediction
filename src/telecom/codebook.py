"""DFT beamforming codebook (1D ULA / 2D UPA) and noiseless bounds for DeepMIMO v4."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS_GAIN = 1e-30


@dataclass(frozen=True)
class BeamGains:
    """Noiseless beamforming gains for a channel matrix and DFT codebook."""

    gain_db: np.ndarray       # (N, B) float32, 10*log10(|w_b^H h|^2)
    best_beam: np.ndarray     # (N,) int16, argmax over codebook
    best_gain_db: np.ndarray  # (N,) float32, Noiseless Exhaustive Search (0 dB reference)
    egc_gain_db: np.ndarray   # (N,) float32, Equal Gain Combining upper bound (analog)
    mrt_gain_db: np.ndarray   # (N,) float32, Matched Filter / MRT upper bound (digital)


def dft_1d_codebook(n_ant: int, n_beams: int) -> np.ndarray:
    """Build normalized 1D DFT steering vectors matching DeepMIMO v4 (+1j) phase convention.

    w_k[n] = exp(+j * pi * n * u_k) / sqrt(n_ant),  u_k = -1 + (2k + 1) / n_beams.
    """
    u = -1.0 + (2.0 * np.arange(n_beams, dtype=np.float64) + 1.0) / n_beams
    n = np.arange(n_ant, dtype=np.float64)
    return (np.exp(1j * np.pi * np.outer(u, n)) / np.sqrt(n_ant)).astype(np.complex64)


def build_dft_codebook(
    antenna_shape: tuple[int, int] = (64, 1),
    oversampling: tuple[int, int] = (2, 1),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 1D-ULA or 2D-UPA DFT codebook matching DeepMIMO v4 (Y fast, Z slow).

    Default (64, 1) with oversampling (2, 1) yields 128 narrow horizontal beams (~1.6 deg).
    """
    n_y, n_z = antenna_shape
    k_y, k_z = n_y * oversampling[0], n_z * oversampling[1]

    wy = dft_1d_codebook(n_y, k_y)
    wz = dft_1d_codebook(n_z, k_z) if n_z > 1 else np.ones((1, 1), dtype=np.complex64)
    codebook = np.kron(wz, wy).astype(np.complex64)

    u_y = -1.0 + (2.0 * np.arange(k_y, dtype=np.float32) + 1.0) / k_y
    u_z = (
        -1.0 + (2.0 * np.arange(k_z, dtype=np.float32) + 1.0) / k_z
        if n_z > 1
        else np.array([0.0], dtype=np.float32)
    )
    return codebook, u_y, u_z


def beam_angles_deg(u: np.ndarray) -> np.ndarray:
    """Convert ULA spatial frequency u = sin(phi) into physical azimuth angles in degrees."""
    return np.rad2deg(np.arcsin(np.clip(u, -1.0, 1.0))).astype(np.float32)


def compute_beam_gains(channels: np.ndarray, codebook: np.ndarray) -> BeamGains:
    """Evaluate all codebook beams against complex channels alongside EGC and MRT bounds."""
    h = np.asarray(channels, dtype=np.complex64)
    w = np.asarray(codebook, dtype=np.complex64)
    n_ant = h.shape[1]

    proj = h @ w.conj().T
    gain_lin = np.abs(proj) ** 2
    gain_db = (10.0 * np.log10(gain_lin + EPS_GAIN)).astype(np.float32)

    best_beam = np.argmax(gain_lin, axis=1).astype(np.int16)
    best_gain_db = gain_db[np.arange(len(h)), best_beam]

    egc_lin = (np.sum(np.abs(h), axis=1) ** 2) / float(n_ant)
    mrt_lin = np.sum(np.abs(h) ** 2, axis=1)

    return BeamGains(
        gain_db=gain_db,
        best_beam=best_beam,
        best_gain_db=best_gain_db,
        egc_gain_db=(10.0 * np.log10(egc_lin + EPS_GAIN)).astype(np.float32),
        mrt_gain_db=(10.0 * np.log10(mrt_lin + EPS_GAIN)).astype(np.float32),
    )


def summarize_exhaustive_baseline(
    gains: BeamGains,
    los: np.ndarray,
) -> list[dict[str, float | str | int]]:
    """Summarize Noiseless Exhaustive DFT vs EGC and MRT overall and by LoS/NLoS."""
    masks = [
        ("All users", np.ones(len(los), dtype=bool)),
        ("LoS only", los == 1),
        ("NLoS only", los == 0),
    ]
    rows: list[dict[str, float | str | int]] = []
    for label, mask in masks:
        if not np.any(mask):
            continue
        dft = gains.best_gain_db[mask]
        egc = gains.egc_gain_db[mask]
        mrt = gains.mrt_gain_db[mask]
        gap_egc = egc - dft
        gap_mrt = mrt - dft
        rows.append(
            {
                "subset": label,
                "n_users": int(mask.sum()),
                "mean_dft_db": float(np.mean(dft)),
                "mean_egc_db": float(np.mean(egc)),
                "mean_mrt_db": float(np.mean(mrt)),
                "dft_vs_egc_mean_db": float(np.mean(gap_egc)),
                "dft_vs_egc_p90_db": float(np.quantile(gap_egc, 0.90)),
                "dft_vs_mrt_mean_db": float(np.mean(gap_mrt)),
                "within_1db_of_egc": float(np.mean(gap_egc <= 1.0)),
            }
        )
    return rows
