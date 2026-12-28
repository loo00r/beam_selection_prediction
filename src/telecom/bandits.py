"""Class C (Step 5.1): Online UCB and Physics-Informed Phase-Retrieval Bandits.

Implements:
- Scale-normalized UCB heuristic over all B codebook arms (for K <= B, visits K distinct
  arms; for K > B, adapts empirical means by running max reward — note: dividing by random
  running max does not preserve classical bounded-reward UCB1 theoretical guarantees).
- Physics-informed Phase Retrieval Bandits (PR-ETC, PR-Greedy) inspired by Qin, Duong, Li &
  Zhang (arXiv:2510.18299v1), using L=1 Variable-Projection least squares (surrogate LS in
  linear power or amplitude domain) on our physical baseband complex-AWGN channel |w^H h + n|^2.
  Note: arXiv:2510.18299v1 models RSS in dBm with additive Gaussian noise, whereas our unified
  benchmark uses complex baseband AWGN (exact likelihood is non-central chi-square / Rice).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

EPS = 1e-30


def _top3_from_scores(
    scores: np.ndarray, indices: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (top1, top3) beam indices; top3 is None when fewer than 3 candidates exist."""
    n_cand = scores.shape[1]
    if n_cand < 3:
        best_pos = np.argmax(scores, axis=1)
        if indices is not None:
            chosen = (
                indices[best_pos]
                if indices.ndim == 1
                else indices[np.arange(len(scores)), best_pos]
            )
        else:
            chosen = best_pos
        return chosen.astype(np.int64), None

    top_pos = np.argpartition(scores, -3, axis=1)[:, -3:]
    rows = np.arange(len(scores))
    order = np.argsort(-scores[rows[:, None], top_pos], axis=1)
    top_sorted = top_pos[rows[:, None], order]
    if indices is not None:
        top_sorted = (
            indices[top_sorted]
            if indices.ndim == 1
            else np.take_along_axis(indices, top_sorted, axis=1)
        )
    return top_sorted[:, 0].astype(np.int64), top_sorted.astype(np.int64)


def _pull_arms(
    h: np.ndarray,
    codebook: np.ndarray,
    arms: np.ndarray,
    noise_var: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Measure noisy RSSI |w_{a}^H h + n|^2 with n ~ CN(0, noise_var) (non-central chi2_2)."""
    w = codebook[arms]  # (N, M) or (N, K, M)
    if arms.ndim == 1:
        y = np.sum(h * w.conj(), axis=1)
    else:
        y = np.einsum("nm,nkm->nk", h, w.conj())
    if noise_var > 0.0:
        std = float(np.sqrt(noise_var / 2.0))
        noise = (
            rng.standard_normal(y.shape, dtype=np.float32)
            + 1j * rng.standard_normal(y.shape, dtype=np.float32)
        ) * np.float32(std)
        y = y + noise
    return (y.real.astype(np.float64) ** 2 + y.imag.astype(np.float64) ** 2)


def _sample_distinct_arms(
    n_users: int, n_beams: int, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw k distinct uniform random arm indices per user (N, k) without boundary bias."""
    scores = rng.random((n_users, n_beams))
    if k >= n_beams:
        return np.argsort(scores, axis=1).astype(np.int64)
    return np.argpartition(scores, k, axis=1)[:, :k].astype(np.int64)


def _sample_exploration_arms(
    n_users: int, n_beams: int, k: int, rng: np.random.Generator, *, replace: bool = False
) -> np.ndarray:
    """Sample K exploration arms per user with a continuous policy across K = B -> B + 1.

    - replace=False: performs full shuffled sweeps of all B arms (k // B times) plus (k % B)
      distinct random arms, avoiding any abrupt unique-beam drop at K = B + 1.
    - replace=True : i.i.d. uniform random sampling with replacement (as in arXiv:2510.18299v1).
    """
    if replace:
        return rng.integers(0, n_beams, size=(n_users, k), dtype=np.int64)
    if k <= n_beams:
        return _sample_distinct_arms(n_users, n_beams, k, rng)
    full_sweeps = k // n_beams
    rem = k % n_beams
    chunks = [_sample_distinct_arms(n_users, n_beams, n_beams, rng) for _ in range(full_sweeps)]
    if rem > 0:
        chunks.append(_sample_distinct_arms(n_users, n_beams, rem, rng))
    return np.concatenate(chunks, axis=1)


def build_pr_dictionary(codebook: np.ndarray, n_grid: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Build analytical ULA array-response magnitudes |w_b^H a(u_g)| and powers |w_b^H a(u_g)|^2.

    Uses the DeepMIMO v4 (+1j) ULA steering convention with zero training data.
    Returns (G_amp, G_pow), each of shape (n_beams, n_grid) float64.
    """
    cb = np.asarray(codebook, dtype=np.complex64)
    n_ant = cb.shape[1]
    u_grid = -1.0 + (2.0 * np.arange(n_grid, dtype=np.float64) + 1.0) / float(n_grid)
    n = np.arange(n_ant, dtype=np.float64)
    a_grid = (np.exp(1j * np.pi * np.outer(u_grid, n)) / np.sqrt(n_ant)).astype(np.complex64)
    g_amp = np.abs(cb @ a_grid.conj().T).astype(np.float64)
    g_pow = np.square(g_amp)
    return g_amp, g_pow


def ucb_bandit(
    h: np.ndarray,
    codebook: np.ndarray,
    noise_var: float,
    pilots_k: int,
    *,
    c: float = float(np.sqrt(2.0)),
    rng: np.random.Generator | None = None,
    return_history: bool = False,
) -> dict[str, np.ndarray]:
    """Unstructured running-max-normalized UCB heuristic over all B codebook arms.

    For K <= B, visits K distinct random arms once each (unstructured initialization phase).
    For K > B, selects arms by mu_a / max_r + c * sqrt(ln(t) / N_a). Note: normalizing by the
    history-dependent max_r handles ~1e-12 RSSI scale but does not preserve classical bounded-
    reward UCB1 theoretical bounds. Omits 'top3' when pilots_k < 3.
    """
    h_c = np.asarray(h, dtype=np.complex64)
    cb = np.asarray(codebook, dtype=np.complex64)
    n_users, n_beams = len(h_c), len(cb)
    if pilots_k < 1:
        raise ValueError("pilots_k must be >= 1.")
    gen = rng if rng is not None else np.random.default_rng()

    init_k = min(pilots_k, n_beams)
    init_arms = _sample_distinct_arms(n_users, n_beams, init_k, gen)
    init_obs = _pull_arms(h_c, cb, init_arms, noise_var, gen)

    if pilots_k <= n_beams:
        chosen, top3 = _top3_from_scores(init_obs, indices=init_arms)
        out: dict[str, np.ndarray] = {"chosen": chosen}
        if top3 is not None:
            out["top3"] = top3
        if return_history:
            out["arms"] = init_arms
            out["obs"] = init_obs
        return out

    rows = np.arange(n_users)
    counts = np.zeros((n_users, n_beams), dtype=np.int64)
    sums = np.zeros((n_users, n_beams), dtype=np.float64)
    counts[rows[:, None], init_arms] = 1
    sums[rows[:, None], init_arms] = init_obs
    max_obs = np.max(init_obs, axis=1, keepdims=True)
    arms_hist = np.empty((n_users, pilots_k), dtype=np.int64) if return_history else None
    obs_hist = np.empty((n_users, pilots_k), dtype=np.float64) if return_history else None
    if arms_hist is not None and obs_hist is not None:
        arms_hist[:, :n_beams] = init_arms
        obs_hist[:, :n_beams] = init_obs

    for t in range(n_beams, pilots_k):
        means = np.divide(sums, np.maximum(counts, 1))
        scale = np.maximum(max_obs, EPS)
        bonus = c * np.sqrt(np.divide(np.log(float(t + 1)), np.maximum(counts, 1)))
        a_next = np.argmax(np.add(np.divide(means, scale), bonus), axis=1)
        obs_t = _pull_arms(h_c, cb, a_next, noise_var, gen)
        counts[rows, a_next] += 1
        sums[rows, a_next] += obs_t
        max_obs = np.maximum(max_obs, obs_t[:, None])
        if arms_hist is not None and obs_hist is not None:
            arms_hist[:, t] = a_next
            obs_hist[:, t] = obs_t

    means = np.where(counts > 0, np.divide(sums, np.maximum(counts, 1)), -np.inf)
    chosen, top3 = _top3_from_scores(means)
    out = {"chosen": chosen}
    if top3 is not None:
        out["top3"] = top3
    if arms_hist is not None and obs_hist is not None:
        out["arms"] = arms_hist
        out["obs"] = obs_hist
    return out


def pr_etc_bandit(
    h: np.ndarray,
    codebook: np.ndarray,
    noise_var: float,
    pilots_k: int,
    *,
    n_grid: int = 512,
    loss: str = "power",
    replace: bool = False,
    rng: np.random.Generator | None = None,
    pr_dict: tuple[np.ndarray, np.ndarray] | None = None,
    return_history: bool = False,
) -> dict[str, np.ndarray]:
    """Phase Retrieval Explore-Then-Commit (PR-ETC, adapted from arXiv:2510.18299v1).

    Explores K random codebook arms, solves L=1 Variable-Projection least squares (surrogate LS
    in linear power or amplitude domain) once over the discrete ULA spatial-frequency grid, and
    commits to the predicted best beam.
    """
    if loss not in {"power", "amplitude"}:
        raise ValueError(f"Unknown loss '{loss}'. Expected 'power' or 'amplitude'.")
    if pilots_k < 1:
        raise ValueError("pilots_k must be >= 1.")

    h_c = np.asarray(h, dtype=np.complex64)
    cb = np.asarray(codebook, dtype=np.complex64)
    n_users, n_beams = len(h_c), len(cb)
    gen = rng if rng is not None else np.random.default_rng()

    g_amp, g_pow = pr_dict if pr_dict is not None else build_pr_dictionary(cb, n_grid=n_grid)
    phi_all = g_pow if loss == "power" else g_amp
    phi_sq_all = np.square(phi_all)

    arms = _sample_exploration_arms(n_users, n_beams, pilots_k, gen, replace=replace)
    obs = _pull_arms(h_c, cb, arms, noise_var, gen)
    y = obs if loss == "power" else np.sqrt(np.maximum(obs, 0.0))

    phi_obs = phi_all[arms]  # (N, K, G)
    num = np.einsum("nk,nkg->ng", y, phi_obs)
    den = np.add(np.sum(phi_sq_all[arms], axis=1), EPS)
    best_g = np.argmax(np.divide(np.square(num), den), axis=1)

    pred_scores = g_pow[:, best_g].T  # (N, B)
    chosen, top3 = _top3_from_scores(pred_scores)
    out: dict[str, np.ndarray] = {"chosen": chosen}
    if top3 is not None:
        out["top3"] = top3
    if return_history:
        out["arms"] = arms
        out["obs"] = obs
    return out


def pr_greedy_bandit(
    h: np.ndarray,
    codebook: np.ndarray,
    noise_var: float,
    pilots_k: int,
    *,
    init_k: int = 2,
    n_grid: int = 512,
    loss: str = "power",
    allow_repeat: bool = True,
    rng: np.random.Generator | None = None,
    pr_dict: tuple[np.ndarray, np.ndarray] | None = None,
    return_history: bool = False,
) -> dict[str, np.ndarray]:
    """Phase Retrieval Greedy (PR-Greedy, adapted from arXiv:2510.18299v1).

    Starts with init_k random exploration pilots (minimum 2 for determined L=1 LS), then at
    every step t = init_k..K-1 updates the L=1 Variable-Projection surrogate LS fit from the
    user's history and greedily probes the predicted peak beam.

    Parameters
    ----------
    allow_repeat : bool
        - True (default): online cumulative-regret policy (re-pulling allowed; lowers in-flight
          step regret and averages noise on the winning arm, but can lock early).
        - False: pure-exploration best-arm-identification (BAI) variant prohibiting duplicate
          pulls while unprobed beams remain, maximizing final Z1 beam accuracy.
    """
    if loss not in {"power", "amplitude"}:
        raise ValueError(f"Unknown loss '{loss}'. Expected 'power' or 'amplitude'.")
    if pilots_k < 1:
        raise ValueError("pilots_k must be >= 1.")

    h_c = np.asarray(h, dtype=np.complex64)
    cb = np.asarray(codebook, dtype=np.complex64)
    n_users, n_beams = len(h_c), len(cb)
    gen = rng if rng is not None else np.random.default_rng()

    g_amp, g_pow = pr_dict if pr_dict is not None else build_pr_dictionary(cb, n_grid=n_grid)
    phi_all = g_pow if loss == "power" else g_amp
    phi_sq_all = np.square(phi_all)
    grid_best_arm = np.argmax(g_pow, axis=0).astype(np.int64)  # (G,)

    m0 = min(max(1, init_k), pilots_k, n_beams)
    init_arms = _sample_distinct_arms(n_users, n_beams, m0, gen)
    init_obs = _pull_arms(h_c, cb, init_arms, noise_var, gen)
    init_y = init_obs if loss == "power" else np.sqrt(np.maximum(init_obs, 0.0))

    # Additive sufficient statistics for L=1 Variable-Projection LS on the discrete grid:
    # num[i, g] = sum_tau y_{i,tau} * phi(a_{i,tau}, g),  den[i, g] = sum_tau phi(a_{i,tau}, g)^2
    num = np.einsum("nk,nkg->ng", init_y, phi_all[init_arms])
    den = np.sum(phi_sq_all[init_arms], axis=1)

    rows = np.arange(n_users)
    pulled = np.zeros((n_users, n_beams), dtype=bool) if not allow_repeat else None
    if pulled is not None:
        pulled[rows[:, None], init_arms] = True
    arms_hist = np.empty((n_users, pilots_k), dtype=np.int64) if return_history else None
    obs_hist = np.empty((n_users, pilots_k), dtype=np.float64) if return_history else None
    if arms_hist is not None and obs_hist is not None:
        arms_hist[:, :m0] = init_arms
        obs_hist[:, :m0] = init_obs

    for t in range(m0, pilots_k):
        best_g = np.argmax(np.divide(np.square(num), np.add(den, EPS)), axis=1)
        if pulled is None:
            a_next = grid_best_arm[best_g]
        else:
            cand_scores = g_pow[:, best_g].T
            has_unpulled = np.logical_not(np.all(pulled, axis=1))
            mask = np.logical_and(pulled, has_unpulled[:, None])
            masked = np.where(mask, -1.0, cand_scores)
            a_next = np.argmax(masked, axis=1)
            pulled[rows, a_next] = True
        obs_t = _pull_arms(h_c, cb, a_next, noise_var, gen)
        y_t = obs_t if loss == "power" else np.sqrt(np.maximum(obs_t, 0.0))
        num += y_t[:, None] * phi_all[a_next]
        den += phi_sq_all[a_next]
        if arms_hist is not None and obs_hist is not None:
            arms_hist[:, t] = a_next
            obs_hist[:, t] = obs_t

    best_g = np.argmax(np.divide(np.square(num), np.add(den, EPS)), axis=1)
    pred_scores = g_pow[:, best_g].T  # (N, B)
    chosen, top3 = _top3_from_scores(pred_scores)
    out: dict[str, np.ndarray] = {"chosen": chosen}
    if top3 is not None:
        out["top3"] = top3
    if arms_hist is not None and obs_hist is not None:
        out["arms"] = arms_hist
        out["obs"] = obs_hist
    return out


def fit_pr_l2_single(
    arms: np.ndarray,
    obs: np.ndarray,
    codebook: np.ndarray,
    *,
    n_grid: int = 512,
    max_nfev: int = 40,
    pr_dict: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Two-path (L=2) continuous Phase Retrieval surrogate LS for one user via nonlinear LS.

    Fits 5 continuous parameters (u1, |b1|, u2, Re(b2), Im(b2)) after fixing global phase;
    requires at least 5 observations. Used as a computational/statistical ablation against L=1.
    """
    arms_arr = np.asarray(arms, dtype=np.int64)
    obs_arr = np.asarray(obs, dtype=np.float64)
    if len(arms_arr) < 5 or len(obs_arr) != len(arms_arr):
        raise ValueError(
            f"L=2 fit has 5 continuous parameters and requires >= 5 matched observations; "
            f"got len(arms)={len(arms_arr)}, len(obs)={len(obs_arr)}."
        )

    cb = np.asarray(codebook, dtype=np.complex128)
    n_ant = cb.shape[1]
    n_idx = np.arange(n_ant, dtype=np.float64)
    _, g_pow = pr_dict if pr_dict is not None else build_pr_dictionary(codebook, n_grid=n_grid)
    grid_size = int(g_pow.shape[1])
    u_grid = -1.0 + (2.0 * np.arange(grid_size, dtype=np.float64) + 1.0) / float(grid_size)

    phi = g_pow[arms_arr]
    den = np.add(np.sum(np.square(phi), axis=0), EPS)
    num1 = obs_arr @ phi
    g1 = int(np.argmax(np.divide(np.square(num1), den)))
    alpha1 = max(float(num1[g1] / den[g1]), EPS)

    res1 = np.maximum(obs_arr - alpha1 * phi[:, g1], 0.0)
    num2 = res1 @ phi
    g2 = int(np.argmax(np.divide(np.square(num2), den)))
    alpha2 = max(float(num2[g2] / den[g2]), 0.0)

    scale = max(float(np.max(obs_arr)), EPS)
    y_norm = obs_arr / scale
    b1_0 = min(float(np.sqrt(alpha1 / scale)), 49.0)
    b2_0 = min(float(0.5 * np.sqrt(alpha2 / scale)), 49.0)

    w_all = cb.conj()
    w_sub = w_all[arms_arr]

    def _resp(w_mat: np.ndarray, u: float) -> np.ndarray:
        return w_mat @ (np.exp(1j * np.pi * n_idx * u) / np.sqrt(n_ant))

    def _resid(x: np.ndarray) -> np.ndarray:
        pred = np.abs(x[1] * _resp(w_sub, x[0]) + (x[3] + 1j * x[4]) * _resp(w_sub, x[2])) ** 2
        return pred - y_norm

    x0 = np.array([u_grid[g1], b1_0, u_grid[g2], b2_0, 0.0], dtype=np.float64)
    lb = np.array([-1.0, 0.0, -1.0, -50.0, -50.0], dtype=np.float64)
    ub = np.array([1.0, 50.0, 1.0, 50.0, 50.0], dtype=np.float64)
    sol = least_squares(_resid, x0, bounds=(lb, ub), max_nfev=max_nfev)
    x = sol.x
    return np.abs(x[1] * _resp(w_all, x[0]) + (x[3] + 1j * x[4]) * _resp(w_all, x[2])) ** 2
