"""Stage 7 (Level B): Shared zero-shot degradation utilities, shift cache loader, and Pareto filter.

Supports all 4 paradigms (Classes A, B, C, D) on identical shifted environments without retraining:
  - Hardware RF phase impairment (element-wise Gaussian phase mismatch, Zhang et al. 2021)
  - Cached shift dataset loading (cross-BS TX_2, NLoS RX_2/RX_3, cross-frequency O1_60)
  - Driving trajectory extraction along N-S ('y', RX_1) or E-W ('x', RX_2/RX_3) streets
  - Exact 2D/multi-objective Pareto-front identification (non-dominated filter)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .class_b import probe_features
from .codebook import build_dft_codebook, compute_beam_gains
from .o1_loader import DEFAULT_SCENARIOS_DIR, load_o1_scenario
from .trajectories import LOCAL_TRACK_OFFSETS


@dataclass(frozen=True)
class ShiftDataset:
    """Cached narrowband MISO shift scenario on canonical ULA 32x1 -> 64 DFT."""

    name: str
    pos: np.ndarray       # (N, 2) float32
    bs_pos: np.ndarray    # (2,) float32
    los: np.ndarray       # (N,) int8 (1=LoS, 0=NLoS)
    h: np.ndarray         # (N, 32) complex64
    aod_az: np.ndarray    # (N,) float32
    gain_db: np.ndarray   # (N, 64) float32
    best: np.ndarray      # (N,) int16


def load_or_build_shift_dataset(
    name: str,
    scenario: str,
    bs_name: str,
    rx_names: tuple[str, ...],
    cache_path: Path,
    *,
    los_filter: int | None = None,
    target_spacing_m: float = 1.0,
    scenarios_dir: Path = DEFAULT_SCENARIOS_DIR,
) -> ShiftDataset:
    """Load cached shift scenario (.npz) or build once from DeepMIMO v4 without reloading."""
    cache = Path(cache_path)
    if cache.exists():
        raw = dict(np.load(cache))
        return ShiftDataset(
            name=name,
            pos=raw["pos"],
            bs_pos=raw["bs_pos"],
            los=raw["los"],
            h=raw["h"],
            aod_az=raw["aod_az"],
            gain_db=raw["gain_db"],
            best=raw["best"],
        )

    o1 = load_o1_scenario(
        scenario=scenario,
        bs_name=bs_name,
        rx_names=rx_names,
        target_spacing_m=target_spacing_m,
        bs_antenna_shape=(32, 1),
        scenarios_dir=scenarios_dir,
    )
    keep = np.ones(len(o1.los), dtype=bool)
    if los_filter is not None:
        keep &= o1.los == int(los_filter)
    if not np.any(keep):
        raise RuntimeError(
            f"No users matched los_filter={los_filter} for {scenario}/{bs_name}/{rx_names}."
        )

    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    h_sel = o1.channels[keep].astype(np.complex64)
    bg = compute_beam_gains(h_sel, w64)
    gain_db = bg.gain_db.astype(np.float32)
    best = bg.best_beam.astype(np.int16)

    out = {
        "pos": o1.rx_pos[keep, :2].astype(np.float32),
        "bs_pos": o1.tx_pos[:2].astype(np.float32),
        "los": o1.los[keep].astype(np.int8),
        "h": h_sel,
        "aod_az": o1.aod_az[keep].astype(np.float32),
        "gain_db": gain_db,
        "best": best,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return ShiftDataset(name=name, **out)


def apply_phase_impairment(
    h: np.ndarray,
    sigma_deg: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply static per-antenna RF phase-shifter error Delta_phi ~ N(0, sigma_deg^2).

    Physical equivalence: w_impaired = w * exp(+j*dphi) <=> h_eff = h * exp(-j*dphi),
    so |w_impaired^H h|^2 == |w^H h_eff|^2 for every codebook/analog beam vector w.
    """
    h_arr = np.asarray(h, dtype=np.complex64)
    if sigma_deg <= 0.0:
        return h_arr.copy()
    sigma_rad = float(np.deg2rad(sigma_deg))
    dphi = rng.normal(0.0, sigma_rad, size=(1, h_arr.shape[1])).astype(np.float32)
    phase_err = np.exp(-1j * dphi).astype(np.complex64)
    return np.multiply(h_arr, phase_err)


def build_axis_trajectories(
    pos: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    seq_len: int = 8,
    pred_len: int = 4,
    speed_ms: float = 10.0,
    dt_s: float = 0.1,
    axis: str = "y",
) -> np.ndarray:
    """Generate bidirectional driving trajectories along 'y' (N-S RX_1) or 'x' (E-W RX_2/RX_3)."""
    if axis not in {"x", "y"}:
        raise ValueError(f"Unsupported axis '{axis}'. Expected 'x' or 'y'.")
    valid_mask = np.ones(len(pos), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)

    xs = np.unique(np.round(pos[:, 0], 2))
    ys = np.unique(np.round(pos[:, 1], 2))
    x_to_i = {float(v): i for i, v in enumerate(xs)}
    y_to_i = {float(v): i for i, v in enumerate(ys)}

    grid = np.full((len(xs), len(ys)), -1, dtype=np.int32)
    for idx, (x, y) in enumerate(np.round(pos, 2)):
        grid[x_to_i[float(x)], y_to_i[float(y)]] = idx

    total_steps = seq_len + pred_len
    step_offsets = np.rint(np.arange(total_steps) * (speed_ms * dt_s)).astype(np.int64)
    span = int(step_offsets[-1])

    seqs: list[np.ndarray] = []
    if axis == "y":
        for ix in range(len(xs)):
            line = grid[ix]
            for iy in range(len(ys) - span):
                seq = line[iy + step_offsets]
                if np.all(seq >= 0) and np.all(valid_mask[seq]):
                    seqs.append(seq)
                    seqs.append(seq[::-1])
    else:
        for iy in range(len(ys)):
            line = grid[:, iy]
            for ix in range(len(xs) - span):
                seq = line[ix + step_offsets]
                if np.all(seq >= 0) and np.all(valid_mask[seq]):
                    seqs.append(seq)
                    seqs.append(seq[::-1])

    return np.asarray(seqs, dtype=np.int32) if seqs else np.empty((0, total_steps), dtype=np.int32)


def extract_shift_trajectory_features(
    h: np.ndarray,
    codebook: np.ndarray,
    seq_idx: np.ndarray,
    *,
    seq_len: int = 8,
    noise_var: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build identical 8-dim causal historical features for any shifted/impaired channel matrix."""
    gen = rng if rng is not None else np.random.default_rng()
    n_seq = len(seq_idx)
    n_beams = len(codebook)
    u_beams = -1.0 + (2.0 * np.arange(n_beams, dtype=np.float32) + 1.0) / n_beams
    std = float(np.sqrt(noise_var / 2.0)) if noise_var > 0.0 else 0.0

    h_past = np.asarray(h, dtype=np.complex64)[seq_idx[:, :seq_len]]  # (N, L, M)
    w_h = np.asarray(codebook, dtype=np.complex64).conj().T
    y = h_past @ w_h
    if std > 0.0:
        noise = (
            gen.standard_normal(y.shape, dtype=np.float32)
            + 1j * gen.standard_normal(y.shape, dtype=np.float32)
        ) * np.float32(std)
        y = np.add(y, noise)
    p_all = np.add(np.square(y.real.astype(np.float64)), np.square(y.imag.astype(np.float64)))

    obs_beams = np.argmax(p_all, axis=2)
    cand = (obs_beams[:, :, None] + LOCAL_TRACK_OFFSETS[None, None, :]) % n_beams
    p_loc = np.take_along_axis(p_all, cand, axis=2)
    rel_loc = probe_features(p_loc.reshape(-1, 5), min_rel_db=-30.0).reshape(n_seq, seq_len, 5) / 30.0

    u_obs = u_beams[obs_beams]
    feats = np.empty((n_seq, seq_len, 8), dtype=np.float32)
    feats[:, :, 0] = np.cos(np.pi * u_obs)
    feats[:, :, 1] = np.sin(np.pi * u_obs)
    feats[:, :, 2] = u_obs
    feats[:, :, 3:8] = rel_loc
    return feats, obs_beams[:, -1].astype(np.int64)


def pareto_front_mask(costs: np.ndarray, *, atol: float = 1e-12) -> np.ndarray:
    """Return boolean mask of non-dominated points (all columns minimized).

    Point i is dominated iff there exists j != i with costs[j] <= costs[i] + atol
    in all objectives and costs[j] < costs[i] - atol in at least one objective.
    """
    c = np.asarray(costs, dtype=np.float64)
    if c.ndim != 2 or len(c) == 0:
        raise ValueError(f"Expected non-empty 2D cost matrix (N, D), got shape {c.shape}.")
    n = len(c)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        le_all = np.all(c <= c[i] + atol, axis=1)
        lt_any = np.any(c < c[i] - atol, axis=1)
        le_all[i] = False
        if np.any(np.logical_and(le_all, lt_any)):
            is_pareto[i] = False
    return is_pareto
