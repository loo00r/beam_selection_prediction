"""Random Fourier Features (RFF) and ISOMAP Channel Charting (arXiv:2312.02239) on CUDA/CPU."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.manifold import Isomap
from torch import nn

from .class_b import apply_standardizer, fit_standardizer


class RandomFourierFeatures(nn.Module):
    """Fixed Gaussian Random Fourier Features layer: [cos(2*pi*xB), sin(2*pi*xB)] / sqrt(D)."""

    def __init__(self, in_dim: int, n_rff: int = 256, sigma: float = 0.5, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        b_mat = torch.randn(in_dim, n_rff, generator=gen) * float(sigma)
        self.register_buffer("b_mat", b_mat)
        self.scale = 1.0 / math.sqrt(n_rff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = (2.0 * math.pi) * (x @ self.b_mat)
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1) * self.scale


class RFFLinearClassifier(nn.Module):
    """Single linear layer over fixed RFF kernel expansion (2*n_rff -> n_classes)."""

    def __init__(
        self,
        in_dim: int,
        n_rff: int = 256,
        sigma: float = 0.5,
        n_classes: int = 64,
        seed: int = 0,
    ):
        super().__init__()
        self.rff = RandomFourierFeatures(in_dim, n_rff=n_rff, sigma=sigma, seed=seed)
        self.head = nn.Linear(2 * n_rff, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.rff(x))


class RFFMLPClassifier(nn.Module):
    """RFF-encoded MLP decoder matching arXiv:2312.02239 (RFF -> 128 -> 128 -> 64)."""

    def __init__(
        self,
        in_dim: int,
        n_rff: int = 64,
        sigma: float = 0.5,
        hidden: tuple[int, int] = (128, 128),
        n_classes: int = 64,
        seed: int = 0,
    ):
        super().__init__()
        self.rff = RandomFourierFeatures(in_dim, n_rff=n_rff, sigma=sigma, seed=seed)
        self.net = nn.Sequential(
            nn.Linear(2 * n_rff, hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Linear(hidden[1], n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.rff(x))


@dataclass(frozen=True)
class TrainedRFF:
    model: nn.Module
    mu: np.ndarray
    std: np.ndarray
    sigma: float
    train_time_s: float
    best_epoch: int
    device: str


def fit_rff_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    kind: str = "mlp",
    n_rff: int = 64,
    sigma_grid: tuple[float, ...] = (0.1, 0.3, 0.7),
    n_classes: int = 64,
    lr: float = 2e-3,
    batch_size: int = 256,
    max_epochs: int = 120,
    patience: int = 15,
    seed: int = 0,
    device: str = "cuda",
) -> TrainedRFF:
    """Train RFF-Linear or RFF-MLP strictly on train, tuning sigma & early stopping on cal."""
    if kind not in {"linear", "mlp"}:
        raise ValueError(f"Unknown RFF kind '{kind}'. Expected 'linear' or 'mlp'.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{device}' requested for RFF training, but CUDA unavailable.")
    dev = torch.device(device)

    mu, std = fit_standardizer(x_train)
    xtr = torch.from_numpy(apply_standardizer(x_train, mu, std)).to(dev)
    ytr = torch.from_numpy(np.asarray(y_train, dtype=np.int64)).to(dev)
    xca = torch.from_numpy(apply_standardizer(x_cal, mu, std)).to(dev)
    yca = torch.from_numpy(np.asarray(y_cal, dtype=np.int64)).to(dev)

    loss_fn = nn.CrossEntropyLoss()
    overall_best_loss = float("inf")
    best_result: TrainedRFF | None = None

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_total = time.perf_counter()

    for sigma in sigma_grid:
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        if kind == "linear":
            model: nn.Module = RFFLinearClassifier(
                xtr.shape[1], n_rff=n_rff, sigma=sigma, n_classes=n_classes, seed=seed
            ).to(dev)
        else:
            model = RFFMLPClassifier(
                xtr.shape[1], n_rff=n_rff, sigma=sigma, n_classes=n_classes, seed=seed
            ).to(dev)

        opt = torch.optim.Adam(model.parameters(), lr=lr)
        gen = torch.Generator(device=dev).manual_seed(seed)
        best_val, best_ep, bad = float("inf"), 0, 0
        best_state: dict[str, torch.Tensor] | None = None

        for epoch in range(1, max_epochs + 1):
            model.train()
            perm = torch.randperm(len(xtr), generator=gen, device=dev)
            for i in range(0, len(xtr), batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(xtr[idx]), ytr[idx])
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(model(xca), yca).item())
            if val_loss < best_val - 1e-4:
                best_val, best_ep, bad = val_loss, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        if best_val < overall_best_loss:
            overall_best_loss = best_val
            best_result = TrainedRFF(model, mu, std, float(sigma), 0.0, best_ep, device)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    total_time = time.perf_counter() - t_total
    assert best_result is not None
    return TrainedRFF(
        best_result.model, best_result.mu, best_result.std,
        best_result.sigma, total_time, best_result.best_epoch, device,
    )


@torch.no_grad()
def predict_rff_topk(trained: TrainedRFF, x: np.ndarray, k: int = 3) -> dict[str, np.ndarray]:
    dev = torch.device(trained.device)
    xt = torch.from_numpy(apply_standardizer(x, trained.mu, trained.std)).to(dev)
    logits = trained.model(xt)
    top3 = torch.topk(logits, k=k, dim=1).indices.cpu().numpy().astype(np.int64)
    return {"chosen": top3[:, 0], "top3": top3}


@dataclass(frozen=True)
class ChannelChartIsomap:
    isomap: Isomap
    mu: np.ndarray
    std: np.ndarray
    fit_time_s: float


def fit_isomap_chart(
    x_train: np.ndarray,
    *,
    n_components: int = 2,
    n_neighbors: int = 15,
    max_landmarks: int = 2500,
    seed: int = 0,
) -> ChannelChartIsomap:
    """Fit unsupervised ISOMAP channel chart strictly on train landmarks (zero leakage)."""
    t0 = time.perf_counter()
    mu, std = fit_standardizer(x_train)
    x_s = apply_standardizer(x_train, mu, std)
    if len(x_s) > max_landmarks:
        idx = np.random.default_rng(seed).choice(len(x_s), size=max_landmarks, replace=False)
        x_fit = x_s[idx]
    else:
        x_fit = x_s
    iso = Isomap(n_neighbors=n_neighbors, n_components=n_components)
    iso.fit(x_fit)
    return ChannelChartIsomap(iso, mu, std, time.perf_counter() - t0)


def transform_isomap_chart(chart: ChannelChartIsomap, x: np.ndarray) -> np.ndarray:
    return chart.isomap.transform(apply_standardizer(x, chart.mu, chart.std)).astype(np.float32)
