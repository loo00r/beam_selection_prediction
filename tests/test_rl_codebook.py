"""Unit tests for Stage 5 Step 5.2 RL beam codebooks (DDPG vs SAC on CUDA)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from telecom.rl_codebook import (
    cluster_users_by_rssi,
    fit_oracle_cluster_codebook,
    phase_levels,
    predict_rl_codebook,
    predict_rl_codebook_cuda,
    train_rl_codebook,
)


def _synth_clustered_channels(n_ant: int = 32) -> np.ndarray:
    """Create 2 well-separated angular user clusters on a 32-element ULA (~1e-6 scale)."""
    rng = np.random.default_rng(7)
    n = np.arange(n_ant, dtype=np.float64)
    u_a = rng.uniform(-0.75, -0.65, size=60)
    u_b = rng.uniform(0.55, 0.65, size=60)
    u = np.concatenate([u_a, u_b])
    phases = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=len(u)))
    # Vary amplitude by 10x across users to verify scale-invariant RSSI clustering
    amps = rng.uniform(1e-6, 1e-5, size=len(u))
    h = (amps * phases)[:, None] * np.exp(1j * np.pi * np.outer(u, n)) / np.sqrt(n_ant)
    return h.astype(np.complex64)


def test_rssi_clustering_and_4bit_oracle_properties() -> None:
    h = _synth_clustered_channels()
    clusters = cluster_users_by_rssi(h, n_clusters=2, n_sense=20, n_bits=4, seed=0)
    assert clusters.labels.shape == (len(h),)
    assert set(clusters.labels.tolist()) == {0, 1}
    # Clusters should separate the two angular groups cleanly despite 10x amplitude variation
    purity = max(
        float(np.mean(clusters.labels[:60] == 0) + np.mean(clusters.labels[60:] == 1)) / 2.0,
        float(np.mean(clusters.labels[:60] == 1) + np.mean(clusters.labels[60:] == 0)) / 2.0,
    )
    assert purity > 0.95

    cb, gains = fit_oracle_cluster_codebook(h, clusters, n_bits=4)
    assert cb.shape == (2, 32)
    # Unit norm and exact constant-modulus |w_m| = 1/sqrt(32)
    assert np.allclose(np.abs(cb), 1.0 / np.sqrt(32.0), atol=1e-5)
    # All phases lie strictly on the 4-bit phase-shifter grid
    levels = phase_levels(4)
    ang = np.angle(cb)
    min_dist = np.min(np.abs(np.angle(np.exp(1j * (ang[:, :, None] - levels[None, None, :])))), axis=-1)
    assert float(np.max(min_dist)) < 1e-4
    # Oracle normalized RSSI gain should be high (>12 out of 32) for 0.10-wide LoS clusters
    assert float(np.min(gains)) > 12.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_ddpg_and_sac_cuda_converge_and_respect_4bit_constant_modulus() -> None:
    h = _synth_clustered_channels()
    clusters = cluster_users_by_rssi(h, n_clusters=2, n_sense=20, n_bits=4, seed=0)
    levels = phase_levels(4)

    for algo in ("ddpg", "sac"):
        res = train_rl_codebook(
            h,
            clusters,
            algo=algo,
            n_bits=4,
            n_steps=450,
            warmup_steps=64,
            batch_size=64,
            fb_noise_std=0.0,
            seed=0,
            device="cuda",
        )
        assert res.codebook.shape == (2, 32)
        assert np.allclose(np.abs(res.codebook), 1.0 / np.sqrt(32.0), atol=1e-5)
        ang = np.angle(res.codebook)
        min_dist = np.min(
            np.abs(np.angle(np.exp(1j * (ang[:, :, None] - levels[None, None, :])))), axis=-1
        )
        assert float(np.max(min_dist)) < 1e-4
        # Both RL agents must achieve >= 75% of the 4-bit oracle gain on synthetic clusters
        ratio = float(np.mean(res.cluster_gains_true / res.oracle_cluster_gains))
        assert ratio >= 0.75, f"{algo} convergence ratio too low: {ratio:.3f}"

        out_cpu = predict_rl_codebook(h, res.codebook, noise_var=0.0, rng=np.random.default_rng(0))
        out_gpu = predict_rl_codebook_cuda(
            h,
            torch.from_numpy(h).cuda(),
            torch.from_numpy(res.codebook).cuda(),
            res.codebook,
            noise_var=0.0,
            seed=0,
        )
        assert np.allclose(out_cpu["achieved_gain_db"], out_gpu["achieved_gain_db"], atol=1e-3)
