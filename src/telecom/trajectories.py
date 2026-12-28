"""Spatially-disjoint street-driving trajectories shared by Class B (LSTM) and Class D (BP-LLM).

Adapted from external/Beam-prediction-LLM/deepmimo_generate_data/gen_training_data.py
with strict tile-split isolation (every point of a train/cal/test trajectory lies inside
its own spatial split, eliminating the train/test trajectory overlap in the upstream repo).
"""

from __future__ import annotations

import numpy as np

from .class_b import probe_features
from .dataset import BenchmarkData

LOCAL_TRACK_OFFSETS = np.array([-2, -1, 0, 1, 2], dtype=np.int64)


def build_street_trajectories(
    ds: BenchmarkData,
    *,
    seq_len: int = 8,
    pred_len: int = 4,
    speed_ms: float = 10.0,
    dt_s: float = 0.1,
) -> dict[str, np.ndarray]:
    """Generate north/south street trajectories on the 1 m RX_1 grid strictly within each split."""
    xs = np.unique(np.round(ds.pos[:, 0], 2))
    ys = np.unique(np.round(ds.pos[:, 1], 2))
    x_to_i = {float(v): i for i, v in enumerate(xs)}
    y_to_i = {float(v): i for i, v in enumerate(ys)}

    grid = np.full((len(xs), len(ys)), -1, dtype=np.int32)
    for idx, (x, y) in enumerate(np.round(ds.pos, 2)):
        grid[x_to_i[float(x)], y_to_i[float(y)]] = idx

    total_steps = seq_len + pred_len
    step_offsets = np.rint(np.arange(total_steps) * (speed_ms * dt_s)).astype(np.int64)
    span = int(step_offsets[-1])

    out: dict[str, np.ndarray] = {}
    for name, mask in (("train", ds.train_mask), ("cal", ds.cal_mask), ("test", ds.test_mask)):
        seqs: list[np.ndarray] = []
        for ix in range(len(xs)):
            row = grid[ix]
            for iy in range(len(ys) - span):
                seq = row[iy + step_offsets]
                if np.all(seq >= 0) and np.all(mask[seq]):
                    seqs.append(seq)
                    seqs.append(seq[::-1])  # both north-bound and south-bound travel
        out[name] = np.asarray(seqs, dtype=np.int32) if seqs else np.empty((0, total_steps), np.int32)

    # Core mask evaluated at each prediction horizon endpoint
    out["test_core_targets"] = ds.test_core_mask[out["test"][:, seq_len:]]
    return out


def extract_trajectory_features(
    ds: BenchmarkData,
    seq_idx: np.ndarray,
    codebook: np.ndarray,
    *,
    seq_len: int = 8,
    noise_var: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 8-dim causal historical features per step (BP-LLM beam + 5-neighbor profile).

    At each past step t = 0..seq_len-1, simulates noisy beam observation under cell_median AWGN
    (zero future leakage) and extracts:
      [cos(pi*u_t), sin(pi*u_t), u_t, rel_db(b_t-2 .. b_t+2)]  -> shape (N, seq_len, 8).
    Also returns the last observed beam at t = seq_len - 1 for Last-Beam Hold persistence.
    """
    gen = rng if rng is not None else np.random.default_rng()
    n_seq = len(seq_idx)
    n_beams = len(codebook)
    u_beams = -1.0 + (2.0 * np.arange(n_beams, dtype=np.float32) + 1.0) / n_beams
    std = float(np.sqrt(noise_var / 2.0)) if noise_var > 0.0 else 0.0

    h_past = ds.h[seq_idx[:, :seq_len]]  # (N, seq_len, M)
    w_h = np.asarray(codebook, dtype=np.complex64).conj().T
    y = h_past @ w_h                     # (N, seq_len, 64)
    if std > 0.0:
        noise = (
            gen.standard_normal(y.shape, dtype=np.float32)
            + 1j * gen.standard_normal(y.shape, dtype=np.float32)
        ) * np.float32(std)
        y = y + noise
    p_all = y.real.astype(np.float64) ** 2 + y.imag.astype(np.float64) ** 2

    obs_beams = np.argmax(p_all, axis=2)  # (N, seq_len)
    cand = (obs_beams[:, :, None] + LOCAL_TRACK_OFFSETS[None, None, :]) % n_beams  # (N, L, 5)
    p_loc = np.take_along_axis(p_all, cand, axis=2)  # (N, L, 5)
    rel_loc = probe_features(p_loc.reshape(-1, 5), min_rel_db=-30.0).reshape(n_seq, seq_len, 5) / 30.0

    u_obs = u_beams[obs_beams]
    feats = np.empty((n_seq, seq_len, 8), dtype=np.float32)
    feats[:, :, 0] = np.cos(np.pi * u_obs)
    feats[:, :, 1] = np.sin(np.pi * u_obs)
    feats[:, :, 2] = u_obs
    feats[:, :, 3:8] = rel_loc
    return feats, obs_beams[:, -1].astype(np.int64)
