"""Class A (Non-ML & Statistical) beam selection baselines on canonical ULA 32x1 -> 64 DFT."""

from __future__ import annotations

import numpy as np

from .codebook import build_dft_codebook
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


def build_hierarchical_codebook(
    n_ant: int = 32,
    n_beams: int = 64,
    method: str = "bmw_ss",
    pa_limited: bool = True,
) -> list[np.ndarray]:
    """Build binary-tree hierarchical ULA codebook (Xiao et al., IEEE TWC 2016).

    Layers s = 1..log2(n_beams) have 2^s beams covering equal sectors of u in [-1, 1];
    the final layer equals the canonical DFT codebook.

    Parameters
    ----------
    method : 'deact' | 'bmw_ss'
        - 'deact' : Antenna deactivation (n_a = min(n_ant, 2^s) active elements).
        - 'bmw_ss': Beam Widening via Single-RF Sub-array (Theorem 2, Xiao et al. 2016).
    pa_limited : bool
        If True (realistic per-antenna PA limit), active elements have |w_n| = 1/sqrt(n_ant),
        so turning off antennas reduces total radiated power proportionally to n_a / n_ant.
        If False, each codeword is unit-norm (||w||_2 = 1).
    """
    if method not in {"deact", "bmw_ss"}:
        raise ValueError(f"Unknown hierarchical method '{method}'. Expected 'deact' or 'bmw_ss'.")
    n_layers = n_beams.bit_length() - 1
    log2_n = n_ant.bit_length() - 1
    if n_beams < 2 or 2**n_layers != n_beams or n_ant < 2 or 2**log2_n != n_ant:
        raise ValueError("n_ant and n_beams must be powers of 2.")
    fine_cb, _, _ = build_dft_codebook((n_ant, 1), (n_beams // n_ant, 1))
    layers: list[np.ndarray] = []

    for s in range(1, n_layers):
        nb = 2**s
        w = np.zeros((nb, n_ant), dtype=np.complex64)
        if method == "deact" or s >= log2_n:
            n_a = min(n_ant, nb)
            scale = 1.0 / np.sqrt(n_ant if pa_limited else n_a)
            n_idx = np.arange(n_a, dtype=np.float64)
            for k in range(nb):
                u_c = -1.0 + (2.0 * k + 1.0) / nb
                w[k, :n_a] = (np.exp(1j * np.pi * n_idx * u_c) * scale).astype(np.complex64)
        else:
            r = log2_n - s
            n_s = 2 ** (r // 2)
            m = n_s * nb
            n_a = n_s * m
            scale = 1.0 / np.sqrt(n_ant if pa_limited else n_a)
            l_idx = np.arange(m, dtype=np.float64)
            for k in range(nb):
                u_lo = -1.0 + 2.0 * k / nb
                for idx in range(n_s):
                    u_sub = u_lo + (2.0 * idx + 1.0) / m
                    phase = np.exp(1j * np.pi * idx * (m * u_lo - (m - 1) / m))
                    sub_vec = phase * np.exp(1j * np.pi * l_idx * u_sub) * scale
                    w[k, idx * m : (idx + 1) * m] = sub_vec.astype(np.complex64)
        layers.append(w)

    layers.append(fine_cb.astype(np.complex64))
    return layers


def hierarchical_search(
    h: np.ndarray,
    tree_codebooks: list[np.ndarray],
    noise_var: float,
    rng: np.random.Generator | None = None,
    return_trace: bool = False,
) -> dict[str, np.ndarray]:
    """2-branch binary hierarchical search (K = 2 * len(tree_codebooks) = 12 pilots)."""
    gen = rng if rng is not None else np.random.default_rng()
    h_arr = np.asarray(h, dtype=np.complex64)
    n_users = len(h_arr)
    std = float(np.sqrt(noise_var / 2.0)) if noise_var > 0.0 else 0.0

    nodes = np.zeros(n_users, dtype=np.int64)
    trace: list[np.ndarray] = []

    for w_layer in tree_codebooks:
        cand = np.stack([2 * nodes, 2 * nodes + 1], axis=1)  # (N, 2)
        w_pair = w_layer[cand]                               # (N, 2, M)
        y = np.einsum("nm,nkm->nk", h_arr, w_pair.conj())
        if std > 0.0:
            noise = (
                gen.standard_normal(y.shape, dtype=np.float32)
                + 1j * gen.standard_normal(y.shape, dtype=np.float32)
            ) * np.float32(std)
            y = y + noise
        p = y.real.astype(np.float64) ** 2 + y.imag.astype(np.float64) ** 2
        pick = np.argmax(p, axis=1)
        nodes = cand[np.arange(n_users), pick]
        if return_trace:
            trace.append(nodes.copy())

    out: dict[str, np.ndarray] = {"chosen": nodes}
    if return_trace:
        out["layer_nodes"] = np.stack(trace, axis=1)  # (N, S)
    return out


def greedy_crs_rank(train_gain_db: np.ndarray, eps_db: float = 1.0) -> np.ndarray:
    """Offline greedy max-coverage beam ranking on train (Shafiei et al., 2026).

    Iteratively selects the beam covering the most remaining uncovered train users within
    eps_db of their full-codebook optimum; tie-breaks by total covered train users.
    """
    ideal = np.max(train_gain_db, axis=1, keepdims=True)
    covered_mat = (ideal - train_gain_db) <= eps_db  # (N_train, B)
    n_beams = train_gain_db.shape[1]
    total_cov = covered_mat.sum(axis=0)

    uncovered = np.ones(len(train_gain_db), dtype=bool)
    remaining = np.ones(n_beams, dtype=bool)
    order: list[int] = []

    for _ in range(n_beams):
        gains_cov = covered_mat[uncovered].sum(axis=0) if np.any(uncovered) else np.zeros(n_beams)
        cand = np.flatnonzero(remaining)
        # Primary: newly covered users; tie-break: total train coverage across all users
        best_pos = max(cand, key=lambda b: (int(gains_cov[b]), int(total_cov[b]), -int(b)))
        order.append(int(best_pos))
        remaining[best_pos] = False
        if np.any(uncovered):
            uncovered &= ~covered_mat[:, best_pos]

    return np.array(order, dtype=np.int64)


def calibrate_greedy_crs(
    ranking: np.ndarray,
    cal_gain_db: np.ndarray,
    *,
    eps_db: float = 1.0,
    delta: float = 0.05,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Split-conformal calibration of prefix size k_hat on cal (Shafiei et al., 2026).

    Computes nested nonconformity scores r_i = min {k : best gain in ranking[:k] >= ideal - eps_db}
    and selects k_hat = r_{(ceil((1 - delta) * (n_cal + 1)))}.
    Returns (subset_beams, k_hat, cal_scores).
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}.")

    ideal_cal = np.max(cal_gain_db, axis=1, keepdims=True)
    cov_ordered = (ideal_cal - cal_gain_db[:, ranking]) <= eps_db  # (N_cal, B)
    # Every row has at least one True because ranking is a full permutation of 0..B-1
    r_scores = np.argmax(cov_ordered, axis=1) + 1  # 1-indexed prefix length in 1..B
    r_sorted = np.sort(r_scores)

    n_cal = len(r_sorted)
    q_rank = int(np.ceil((1.0 - delta) * (n_cal + 1)))
    k_hat = int(r_sorted[min(q_rank, n_cal) - 1])
    return ranking[:k_hat].copy(), k_hat, r_scores


def greedy_crs_search(
    h: np.ndarray,
    codebook: np.ndarray,
    subset: np.ndarray,
    noise_var: float,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Online Greedy CRS probing over calibrated shared subset S_{k_hat} (K = len(subset))."""
    powers = measure_pilots(h, codebook[subset], noise_var=noise_var, rng=rng)
    chosen, top3 = _top3_from_scores(powers, indices=subset)
    return {"chosen": chosen, "top3": top3}
