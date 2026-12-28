"""Class C (Step 5.2): RSSI-only RL Beam Codebook Learning (DDPG vs SAC on CUDA).

Adapts:
- DDPG multi-cluster codebook learning (Zhang et al., IEEE TWC 2021, external/Codebook_Learning_RL)
- Stochastic SAC vs DDPG under feedback noise (Nechi et al., arXiv:2603.19930, IEEE ICC 2026)

Key design properties:
- Strictly RSSI-only (zero CSI): users are clustered from random 4-bit sensing-beam power
  correlations (corr_mining) and each RL agent optimizes its 4-bit constant-modulus beam
  purely from scalar cluster-mean RSSI rewards.
- Circular [cos, sin] action/state parameterization removes +-pi wrap discontinuities and tanh
  boundary saturation while enforcing exact 4-bit hardware phase quantization (|w_m| = 1/sqrt(M)).
- Strict CUDA enforcement when device='cuda' (raises RuntimeError if unavailable).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch import nn

from .evaluator import EPS_GAIN, beam_vectors_to_gain_db
from .pilots import measure_pilots


@dataclass(frozen=True)
class RSSIClusters:
    """Unsupervised RSSI-only KMeans user partition fitted strictly on train channels."""

    labels: np.ndarray        # (N_train,) int32 cluster IDs in 0..K-1
    rssi_scale: np.ndarray    # (N_train, 1) float32 sqrt(mean sensing power)
    sensing_beams: np.ndarray # (N_sense, M) complex64 random 4-bit sensing beams


@dataclass(frozen=True)
class TrainedRLCodebook:
    """Learned K-beam 4-bit constant-modulus analog codebook with Z3/Z4 training metadata."""

    algo: str                         # 'ddpg' | 'sac'
    codebook: np.ndarray              # (K, M) complex64 unit-norm 4-bit phase beams
    n_bits: int
    fb_noise_std: float
    train_time_s: float
    train_peak_vram_mb: float
    rl_agent_params: int              # actor + critic params per cluster agent
    deploy_phase_params: int          # K * M deployed phase-shifter weights
    cluster_gains_true: np.ndarray    # (K,) noiseless normalized cluster RSSI gain of policy
    oracle_cluster_gains: np.ndarray  # (K,) 4-bit eigenvector upper bound per cluster
    device: str


def phase_levels(n_bits: int = 4) -> np.ndarray:
    """Return 2^n_bits uniform phase-shifter levels in [-pi, pi)."""
    return np.linspace(-np.pi, np.pi, 2**n_bits, endpoint=False, dtype=np.float32)


def cluster_users_by_rssi(
    h_train: np.ndarray,
    n_clusters: int,
    *,
    n_sense: int = 30,
    n_bits: int = 4,
    seed: int = 0,
) -> RSSIClusters:
    """Partition training users into K clusters purely from random 4-bit sensing-beam RSSI.

    Implements the corr_mining pairwise normalized power-difference feature map from
    external/Codebook_Learning_RL/function_lib.py without touching CSI or test data.
    """
    h = np.asarray(h_train, dtype=np.complex64)
    n_ant = h.shape[1]
    rng = np.random.default_rng(seed)
    levels = phase_levels(n_bits)
    w_sense = (np.exp(1j * rng.choice(levels, size=(n_sense, n_ant))) / np.sqrt(n_ant)).astype(
        np.complex64
    )
    proj = h @ w_sense.conj().T
    p_tr = np.add(np.square(proj.real.astype(np.float64)), np.square(proj.imag.astype(np.float64)))
    p_mean = np.add(np.mean(p_tr, axis=1, keepdims=True), EPS_GAIN)

    iu, ju = np.triu_indices(n_sense, k=1)
    feat = np.divide(np.subtract(p_tr[:, iu], p_tr[:, ju]), p_mean).astype(np.float32)
    labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(feat).labels_
    return RSSIClusters(
        labels=labels.astype(np.int32),
        rssi_scale=np.sqrt(p_mean).astype(np.float32),
        sensing_beams=w_sense,
    )


def fit_oracle_cluster_codebook(
    h_train: np.ndarray,
    clusters: RSSIClusters,
    *,
    n_bits: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute theoretical 4-bit phase-quantized eigenvector upper bound for each cluster.

    Uses the conjugate of the principal eigenvector of H_k^H H_k (since gain = |h w*|^2).
    """
    h_norm = np.divide(np.asarray(h_train, dtype=np.complex64), clusters.rssi_scale)
    n_ant = h_norm.shape[1]
    n_clusters = int(clusters.labels.max()) + 1
    levels = phase_levels(n_bits)
    codebook = np.zeros((n_clusters, n_ant), dtype=np.complex64)
    gains = np.zeros(n_clusters, dtype=np.float32)

    for k in range(n_clusters):
        hk = h_norm[clusters.labels == k]
        # Maximize ||hk w*||^2 -> w* = top eigvec(H^H H) -> w = v.conj()
        cov = hk.astype(np.complex128).conj().T @ hk.astype(np.complex128)
        v = np.linalg.eigh(cov)[1][:, -1].conj()
        ph = np.angle(v)
        q_idx = np.argmin(np.abs(np.angle(np.exp(1j * (ph[:, None] - levels[None, :])))), axis=1)
        wk = (np.exp(1j * levels[q_idx]) / np.sqrt(n_ant)).astype(np.complex64)
        codebook[k] = wk
        proj = hk @ wk.conj()
        gains[k] = float(np.mean(proj.real**2 + proj.imag**2))
    return codebook, gains


def _normalize_cs(u: torch.Tensor, n_ant: int) -> torch.Tensor:
    """Project continuous [ux, uy] (..., 2M) onto unit-circle [cos, sin] per antenna."""
    ux, uy = u[..., :n_ant], u[..., n_ant:]
    r = torch.sqrt(ux * ux + uy * uy + 1e-8)
    return torch.cat([ux / r, uy / r], dim=-1)


def _quantize_cs(
    u: torch.Tensor, n_ant: int, ph_gpu: torch.Tensor, c_lvl: torch.Tensor, s_lvl: torch.Tensor
) -> torch.Tensor:
    """Quantize continuous [ux, uy] (..., 2M) to nearest n_bits discrete [cos, sin] phases."""
    ang = torch.atan2(u[..., n_ant:], u[..., :n_ant])
    diff = torch.angle(torch.exp(1j * (ang.unsqueeze(-1) - ph_gpu)))
    idx = torch.argmin(torch.abs(diff), dim=-1)
    return torch.cat([c_lvl[idx], s_lvl[idx]], dim=-1)


def _eval_cluster_gain_gpu(hk_t: torch.Tensor, cs: torch.Tensor, n_ant: int) -> float:
    """Evaluate mean normalized cluster RSSI gain |w^H h|^2 for one [cos, sin] beam vector."""
    w = torch.complex(cs[:n_ant], cs[n_ant:]) / math.sqrt(float(n_ant))
    proj = hk_t @ w.conj()
    return float(torch.mean(proj.real * proj.real + proj.imag * proj.imag).item())


class _DDPGActor(nn.Module):
    def __init__(self, dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, dim)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(state))


class _SACActor(nn.Module):
    def __init__(self, dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.mu = nn.Linear(hidden, dim)
        self.log_std = nn.Linear(hidden, dim)

    def sample(
        self, state: torch.Tensor, gen: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(state)
        mu = self.mu(h)
        ls = torch.clamp(self.log_std(h), -4.0, 0.5)
        std = torch.exp(ls)
        u = mu + std * torch.randn(mu.shape, device=state.device, generator=gen)
        th = torch.tanh(u)
        log_prob = (
            -0.5 * ((u - mu) / (std + 1e-8)) ** 2
            - ls
            - 0.5 * math.log(2.0 * math.pi)
            - torch.log(1.0 - th * th + 1e-6)
        ).sum(dim=1, keepdim=True)
        return th, log_prob, torch.tanh(mu)


class _QNet(nn.Module):
    def __init__(self, dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action], dim=1))


def _train_single_cluster(
    algo: str,
    hk_t: torch.Tensor,
    n_ant: int,
    ph_gpu: torch.Tensor,
    c_lvl: torch.Tensor,
    s_lvl: torch.Tensor,
    *,
    n_steps: int,
    warmup_steps: int,
    batch_size: int,
    fb_noise_std: float,
    seed: int,
    dev: torch.device,
) -> tuple[np.ndarray, float, int]:
    """Train one DDPG or SAC agent (gamma=0 1-step codebook MDP) on a single user cluster."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    dim = 2 * n_ant

    if algo == "ddpg":
        actor = _DDPGActor(dim).to(dev)
        q1 = _QNet(dim).to(dev)
        opt_a = torch.optim.Adam(actor.parameters(), lr=1e-3)
        opt_q = torch.optim.Adam(q1.parameters(), lr=3e-3)
        n_params = sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in q1.parameters())
    else:
        actor = _SACActor(dim).to(dev)
        q1 = _QNet(dim).to(dev)
        q2 = _QNet(dim).to(dev)
        log_alpha = torch.tensor(math.log(0.1), device=dev, requires_grad=True)
        target_ent = -0.5 * float(dim)
        opt_a = torch.optim.Adam(actor.parameters(), lr=1e-3)
        opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-3)
        opt_al = torch.optim.Adam([log_alpha], lr=3e-3)
        n_params = (
            sum(p.numel() for p in actor.parameters())
            + sum(p.numel() for p in q1.parameters())
            + sum(p.numel() for p in q2.parameters())
            + 1
        )

    buf_s = torch.empty((n_steps, dim), device=dev)
    buf_a = torch.empty((n_steps, dim), device=dev)
    buf_r = torch.empty((n_steps, 1), device=dev)

    state = torch.cat([torch.ones((1, n_ant), device=dev), torch.zeros((1, n_ant), device=dev)], dim=1)
    ou_state = torch.zeros((1, dim), device=dev)

    for t in range(n_steps):
        if t < warmup_steps:
            a_raw = torch.randn((1, dim), device=dev, generator=gen)
        elif algo == "ddpg":
            with torch.no_grad():
                mu = actor(state)
                sigma = max(0.08, 0.8 * (1.0 - float(t) / float(n_steps)))
                ou_state = 0.85 * ou_state + sigma * torch.randn((1, dim), device=dev, generator=gen)
                a_raw = torch.clamp(mu + ou_state, -1.0, 1.0)
        else:
            with torch.no_grad():
                a_raw, _, _ = actor.sample(state, gen)

        a_cs = _quantize_cs(a_raw, n_ant, ph_gpu, c_lvl, s_lvl)
        g_true = _eval_cluster_gain_gpu(hk_t, a_cs[0], n_ant)
        if fb_noise_std > 0.0:
            eps = fb_noise_std * float(torch.randn((), device=dev, generator=gen).item())
            g_obs = max(1e-4, g_true * (1.0 + eps))
        else:
            g_obs = g_true
        reward = math.log(g_obs + 1e-4)

        buf_s[t] = state[0]
        buf_a[t] = a_cs[0]
        buf_r[t, 0] = reward
        state = a_cs.detach()

        if t >= batch_size:
            idx = torch.randint(0, t + 1, (batch_size,), device=dev, generator=gen)
            sb, ab, rb = buf_s[idx], buf_a[idx], buf_r[idx]
            if algo == "ddpg":
                loss_q = F.mse_loss(q1(sb, ab), rb)
                opt_q.zero_grad()
                loss_q.backward()
                opt_q.step()

                a_pi = _normalize_cs(actor(sb), n_ant)
                loss_a = -q1(sb, a_pi).mean()
                opt_a.zero_grad()
                loss_a.backward()
                opt_a.step()
            else:
                loss_q = F.mse_loss(q1(sb, ab), rb) + F.mse_loss(q2(sb, ab), rb)
                opt_q.zero_grad()
                loss_q.backward()
                opt_q.step()

                a_pi_raw, lp, _ = actor.sample(sb, gen)
                a_pi = _normalize_cs(a_pi_raw, n_ant)
                alpha = log_alpha.exp().detach()
                q_min = torch.min(q1(sb, a_pi), q2(sb, a_pi))
                loss_a = (alpha * lp - q_min).mean()
                opt_a.zero_grad()
                loss_a.backward()
                opt_a.step()

                loss_al = -(log_alpha * (lp.detach() + target_ent)).mean()
                opt_al.zero_grad()
                loss_al.backward()
                opt_al.step()

    # Deploy the trained policy's deterministic action (never cherry-pick a noisy historical fluke)
    with torch.no_grad():
        if algo == "ddpg":
            pol_raw = actor(state)
        else:
            _, _, pol_raw = actor.sample(state, gen)
        pol_cs = _quantize_cs(pol_raw, n_ant, ph_gpu, c_lvl, s_lvl)[0]
    true_gain = _eval_cluster_gain_gpu(hk_t, pol_cs, n_ant)
    cs_np = pol_cs.detach().cpu().numpy()
    wk = ((cs_np[:n_ant] + 1j * cs_np[n_ant:]) / math.sqrt(float(n_ant))).astype(np.complex64)
    return wk, true_gain, int(n_params)


def train_rl_codebook(
    h_train: np.ndarray,
    clusters: RSSIClusters,
    *,
    algo: str = "sac",
    n_bits: int = 4,
    n_steps: int = 1800,
    warmup_steps: int = 128,
    batch_size: int = 128,
    max_cluster_users: int = 512,
    fb_noise_std: float = 0.0,
    seed: int = 0,
    device: str = "cuda",
) -> TrainedRLCodebook:
    """Train a K-beam 4-bit analog codebook strictly from RSSI rewards using DDPG or SAC."""
    if algo not in {"ddpg", "sac"}:
        raise ValueError(f"Unknown RL algorithm '{algo}'. Expected 'ddpg' or 'sac'.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{device}' requested, but torch.cuda.is_available() is False.")
    dev = torch.device(device)

    h_norm = np.divide(np.asarray(h_train, dtype=np.complex64), clusters.rssi_scale)
    n_ant = h_norm.shape[1]
    n_clusters = int(clusters.labels.max()) + 1
    levels = phase_levels(n_bits)
    ph_gpu = torch.from_numpy(levels).to(dev)
    c_lvl = torch.cos(ph_gpu)
    s_lvl = torch.sin(ph_gpu)

    _, oracle_gains = fit_oracle_cluster_codebook(h_train, clusters, n_bits=n_bits)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    rng_sub = np.random.default_rng(seed)
    codebook = np.zeros((n_clusters, n_ant), dtype=np.complex64)
    true_gains = np.zeros(n_clusters, dtype=np.float32)
    agent_params = 0

    for k in range(n_clusters):
        hk = h_norm[clusters.labels == k]
        if len(hk) > max_cluster_users:
            hk = hk[rng_sub.choice(len(hk), size=max_cluster_users, replace=False)]
        hk_t = torch.from_numpy(hk).to(dev)
        wk, g_k, agent_params = _train_single_cluster(
            algo=algo,
            hk_t=hk_t,
            n_ant=n_ant,
            ph_gpu=ph_gpu,
            c_lvl=c_lvl,
            s_lvl=s_lvl,
            n_steps=n_steps,
            warmup_steps=warmup_steps,
            batch_size=batch_size,
            fb_noise_std=fb_noise_std,
            seed=seed * 100 + k,
            dev=dev,
        )
        codebook[k] = wk
        true_gains[k] = g_k

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2))
    else:
        peak_vram = 0.0

    return TrainedRLCodebook(
        algo=algo,
        codebook=codebook,
        n_bits=n_bits,
        fb_noise_std=float(fb_noise_std),
        train_time_s=float(time.perf_counter() - t0),
        train_peak_vram_mb=peak_vram,
        rl_agent_params=agent_params,
        deploy_phase_params=int(n_clusters * n_ant),
        cluster_gains_true=true_gains,
        oracle_cluster_gains=oracle_gains,
        device=device,
    )


def predict_rl_codebook(
    h_test: np.ndarray,
    codebook: np.ndarray,
    noise_var: float,
    *,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Sweep K learned analog beams under physical complex AWGN and return achieved gain (dB)."""
    powers = measure_pilots(h_test, codebook, noise_var=noise_var, rng=rng)
    best_idx = np.argmax(powers, axis=1)
    ach_db = beam_vectors_to_gain_db(h_test, codebook[best_idx])
    return {"achieved_gain_db": ach_db}


def predict_rl_codebook_cuda(
    h_test_np: np.ndarray,
    h_test_gpu: torch.Tensor,
    codebook_gpu: torch.Tensor,
    codebook_np: np.ndarray,
    noise_var: float,
    *,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """GPU-accelerated K-beam analog sweep matching Class B CUDA inference measurement."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for predict_rl_codebook_cuda, but unavailable.")
    with torch.no_grad():
        y = h_test_gpu @ codebook_gpu.conj().T
        if noise_var > 0.0:
            gen = torch.Generator(device=y.device).manual_seed(seed)
            std = float(math.sqrt(noise_var / 2.0))
            nr = torch.randn(y.shape, device=y.device, dtype=torch.float32, generator=gen) * std
            ni = torch.randn(y.shape, device=y.device, dtype=torch.float32, generator=gen) * std
            y = y + torch.complex(nr, ni)
        powers = y.real * y.real + y.imag * y.imag
        best_idx = torch.argmax(powers, dim=1).cpu().numpy()
    ach_db = beam_vectors_to_gain_db(h_test_np, codebook_np[best_idx])
    return {"achieved_gain_db": ach_db}
