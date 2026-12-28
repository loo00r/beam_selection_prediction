"""Class B (Classical ML & DL) beam selection models on canonical ULA 32x1 -> 64 DFT.

Step 4.1 implements waveweaver-style 1-NN and PyTorch CUDA MLP on:
  - User 2D position features (K = 0 pilots)
  - 8 coarse DFT probe measurements (K = 8, plus top-k confirmation K = 8 + k)
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.neighbors import KNeighborsClassifier
from torch import nn

from .class_a import PROBES_8
from .pilots import measure_pilots

EPS_POW = 1e-30


def geo_features(pos: np.ndarray, bs_pos: np.ndarray) -> np.ndarray:
    """5D geometric features matching waveweaver/tasks.py: [dx/100, dy/100, r/100, cos(a), sin(a)]."""
    d = np.asarray(pos, dtype=np.float32) - np.asarray(bs_pos, dtype=np.float32)
    r = np.hypot(d[:, 0], d[:, 1])
    a = np.arctan2(d[:, 1], d[:, 0])
    return np.column_stack([d / 100.0, r / 100.0, np.cos(a), np.sin(a)]).astype(np.float32)


def probe_features(powers: np.ndarray, min_rel_db: float = -40.0) -> np.ndarray:
    """Relative probe gains in dB (matching waveweaver/tasks.py, clipped at min_rel_db)."""
    p_db = 10.0 * np.log10(np.asarray(powers, dtype=np.float64) + EPS_POW)
    rel = p_db - np.max(p_db, axis=1, keepdims=True)
    return np.clip(rel, min_rel_db, 0.0).astype(np.float32)


def fit_standardizer(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute feature mean and std strictly on training split."""
    mu = np.mean(x_train, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(x_train, axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mu, std


def apply_standardizer(x: np.ndarray, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float32) - mu) / std).astype(np.float32)


class TorchMLP(nn.Module):
    """Compact 2-hidden-layer MLP (128 -> 128 -> 64) matching waveweaver architecture on CUDA."""

    def __init__(self, in_dim: int, hidden: tuple[int, int] = (128, 128), n_classes: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Linear(hidden[1], n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass(frozen=True)
class TrainedMLP:
    model: TorchMLP
    mu: np.ndarray
    std: np.ndarray
    train_time_s: float
    best_epoch: int
    device: str


def fit_torch_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    hidden: tuple[int, int] = (128, 128),
    n_classes: int = 64,
    lr: float = 2e-3,
    batch_size: int = 256,
    max_epochs: int = 120,
    patience: int = 15,
    seed: int = 0,
    device: str = "cuda",
) -> TrainedMLP:
    """Train TorchMLP strictly on train with early stopping on cal (zero test leakage)."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{device}' requested for MLP training, but CUDA unavailable.")
    dev = torch.device(device)

    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    mu, std = fit_standardizer(x_train)
    xtr = torch.from_numpy(apply_standardizer(x_train, mu, std)).to(dev)
    ytr = torch.from_numpy(np.asarray(y_train, dtype=np.int64)).to(dev)
    xca = torch.from_numpy(apply_standardizer(x_cal, mu, std)).to(dev)
    yca = torch.from_numpy(np.asarray(y_cal, dtype=np.int64)).to(dev)

    model = TorchMLP(xtr.shape[1], hidden=hidden, n_classes=n_classes).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    gen = torch.Generator(device=dev).manual_seed(seed)
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    bad_epochs = 0

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    n_tr = len(xtr)
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=dev)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(xca), yca).item())
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    train_time_s = time.perf_counter() - t0
    return TrainedMLP(
        model=model, mu=mu, std=std, train_time_s=train_time_s, best_epoch=best_epoch, device=device
    )


@torch.no_grad()
def predict_mlp_topk(
    trained: TrainedMLP,
    x: np.ndarray,
    k: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Run standardized TorchMLP forward pass on its device and return (chosen, topk)."""
    dev = torch.device(trained.device)
    xt = torch.from_numpy(apply_standardizer(x, trained.mu, trained.std)).to(dev)
    logits = trained.model(xt)
    topk = torch.topk(logits, k=k, dim=1).indices.cpu().numpy().astype(np.int64)
    return topk[:, 0], topk


def fit_1nn(x_train: np.ndarray, y_train: np.ndarray) -> tuple[KNeighborsClassifier, np.ndarray, np.ndarray, float]:
    """Fit standardized 1-NN classifier on CPU strictly on train split."""
    t0 = time.perf_counter()
    mu, std = fit_standardizer(x_train)
    knn = KNeighborsClassifier(n_neighbors=1)
    knn.fit(apply_standardizer(x_train, mu, std), np.asarray(y_train, dtype=np.int64))
    return knn, mu, std, time.perf_counter() - t0


def predict_1nn(knn: KNeighborsClassifier, mu: np.ndarray, std: np.ndarray, x: np.ndarray) -> np.ndarray:
    return knn.predict(apply_standardizer(x, mu, std)).astype(np.int64)


def confirm_candidates_with_pilots(
    h: np.ndarray,
    codebook: np.ndarray,
    candidates: np.ndarray,
    noise_var: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Measure top-k candidate beams under AWGN and return the strongest beam per user."""
    h_arr = np.asarray(h, dtype=np.complex64)
    w_cand = np.asarray(codebook, dtype=np.complex64)[candidates]  # (N, k, M)
    y = np.einsum("nm,nkm->nk", h_arr, w_cand.conj())
    if noise_var > 0.0:
        gen = rng if rng is not None else np.random.default_rng()
        std = float(np.sqrt(noise_var / 2.0))
        noise = (
            gen.standard_normal(y.shape, dtype=np.float32)
            + 1j * gen.standard_normal(y.shape, dtype=np.float32)
        ) * np.float32(std)
        y = y + noise
    p = y.real.astype(np.float64) ** 2 + y.imag.astype(np.float64) ** 2
    return candidates[np.arange(len(h_arr)), np.argmax(p, axis=1)].astype(np.int64)


def predict_mlp_on_probes(
    trained: TrainedMLP,
    h: np.ndarray,
    codebook: np.ndarray,
    noise_var: float,
    *,
    confirm_k: int = 1,
    probes: np.ndarray = PROBES_8,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """End-to-end 8-probe measurement -> CUDA MLP -> optional top-k pilot confirmation."""
    gen = rng if rng is not None else np.random.default_rng()
    p1 = measure_pilots(h, codebook[probes], noise_var=noise_var, rng=gen)
    x_probe = probe_features(p1)
    chosen, top3 = predict_mlp_topk(trained, x_probe, k=max(3, confirm_k))
    if confirm_k > 1:
        chosen = confirm_candidates_with_pilots(
            h, codebook, top3[:, :confirm_k], noise_var=noise_var, rng=gen
        )
    return {"chosen": chosen, "top3": top3[:, :3]}
