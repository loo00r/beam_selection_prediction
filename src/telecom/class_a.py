"""Class A (Non-ML & Statistical) beam selection baselines on canonical ULA 32x1 -> 64 DFT."""

from __future__ import annotations

import numpy as np

from .pilots import measure_pilots

# 8 evenly spaced DFT probes partitioning 0..63 into 8 disjoint blocks of 8 (waveweaver/tasks.py)
PROBES_8 = np.arange(4, 64, 8, dtype=np.int64)
LOCAL_OFFSETS_7 = np.array([-4, -3, -2, -1, 1, 2, 3], dtype=np.int64)


def _top3_from_scores(scores: np.ndarray, indices: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    k = min(3, scores.shape[1])
    top_pos = np.argpartition(scores, -k, axis=1)[:, -k:]
    rows = np.arange(len(scores))
    order = np.argsort(-scores[rows[:, None], top_pos], axis=1)
    top_sorted = top_pos[rows[:, None], order]
    if indices is not None:
        top_sorted = indices[top_sorted] if indices.ndim == 1 else np.take_along_axis(indices, top_sorted, axis=1)
    return top_sorted[:, 0].astype(np.int64), top_sorted.astype(np.int64)


def noisy_exhaustive_search(
    h: np.ndarray,
    codebook: np.ndarray,
    noise_var: float,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Exhaustive sweep over all B codebook beams (K = 64 pilots)."""
    powers = measure_pilots(h, codebook, noise_var=noise_var, rng=rng)
    chosen, top3 = _top3_from_scores(powers)
    return {"chosen": chosen, "top3": top3}


def best_of_probes(
    h: np.ndarray,
    codebook: np.ndarray,
    noise_var: float,
    probes: np.ndarray = PROBES_8,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Single-stage coarse sweep over evenly spaced probes (K = 8 pilots, waveweaver)."""
    powers = measure_pilots(h, codebook[probes], noise_var=noise_var, rng=rng)
    chosen, top3 = _top3_from_scores(powers, indices=probes)
    return {"chosen": chosen, "top3": top3}


def probe_plus_local_search(
    h: np.ndarray,
    codebook: np.ndarray,
    noise_var: float,
    probes: np.ndarray = PROBES_8,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Two-stage sweep: 8 coarse probes + 7 unmeasured local neighbors (K = 15 pilots).

    Reuses the Stage-1 measurement of the winning probe (offset 0) so total pilot budget
    is strictly 8 + 7 = 15 transmissions per user.
    """
    gen = rng if rng is not None else np.random.default_rng()
    p1 = measure_pilots(h, codebook[probes], noise_var=noise_var, rng=gen)
    win_pos = np.argmax(p1, axis=1)
    win_beam = probes[win_pos]
    win_power = p1[np.arange(len(h)), win_pos]

    # Stage 2: measure only the 7 unmeasured neighbors in the winning 8-beam block
    neigh_idx = np.clip(win_beam[:, None] + LOCAL_OFFSETS_7[None, :], 0, len(codebook) - 1)
    w_neigh = codebook[neigh_idx]  # (N, 7, M)
    y2 = np.einsum("nm,nkm->nk", np.asarray(h, dtype=np.complex64), w_neigh.conj())
    if noise_var > 0.0:
        std = float(np.sqrt(noise_var / 2.0))
        noise = (
            gen.standard_normal(y2.shape, dtype=np.float32)
            + 1j * gen.standard_normal(y2.shape, dtype=np.float32)
        ) * np.float32(std)
        y2 = y2 + noise
    p2 = y2.real.astype(np.float64) ** 2 + y2.imag.astype(np.float64) ** 2

    all_idx = np.concatenate([win_beam[:, None], neigh_idx], axis=1)       # (N, 8)
    all_pow = np.concatenate([win_power[:, None], p2], axis=1)             # (N, 8)
    chosen, top3 = _top3_from_scores(all_pow, indices=all_idx)
    return {"chosen": chosen, "top3": top3}
