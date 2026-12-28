"""Codebook-based (DLCB) and Grid-Free (DLGF) joint probing-beamforming models on CUDA.

Adapted from Yuqiang Heng's verified PyTorch architecture (external/DLGF/DL_utils.py)
to our canonical MISO ULA 32x1 -> 64 DFT benchmark with train-only delta_train scaling
and cell_median AWGN noise injection inside the probing forward pass.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

EPS_ABS = 1e-12
EPS_POW = 1e-12


class LearnedAnalogProber(nn.Module):
    """Constant-modulus complex analog probing codebook W (K, M) with |w_{k,n}| = 1/sqrt(M)."""

    def __init__(self, n_ant: int, n_probes: int):
        super().__init__()
        self.n_ant = n_ant
        self.n_probes = n_probes
        self.inv_sqrt_m = 1.0 / math.sqrt(n_ant)
        self.w_real = nn.Parameter(torch.empty(n_probes, n_ant))
        self.w_imag = nn.Parameter(torch.empty(n_probes, n_ant))
        nn.init.kaiming_uniform_(self.w_real, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w_imag, a=math.sqrt(5))

    def probing_codebook(self) -> torch.Tensor:
        w = torch.complex(self.w_real, self.w_imag)
        return (w / (w.abs() + EPS_ABS)) * self.inv_sqrt_m

    def forward(
        self,
        h_scaled: torch.Tensor,
        noise_var_scaled: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Compute log-compressed noisy probing powers for scaled channels h / delta_train."""
        w = self.probing_codebook()  # (K, M)
        y = h_scaled @ w.conj().T    # (N, K) complex
        if noise_var_scaled > 0.0:
            std = math.sqrt(noise_var_scaled / 2.0)
            n_r = torch.randn(y.shape, device=y.device, dtype=torch.float32, generator=generator)
            n_i = torch.randn(y.shape, device=y.device, dtype=torch.float32, generator=generator)
            y = y + torch.complex(n_r, n_i) * std
        p = y.real.square() + y.imag.square()
        # Log-compression handles 64 dB dynamic range across 550 m street while staying smooth
        return (torch.log10(p + EPS_POW) + 3.0) / 3.0


class DLCBModel(nn.Module):
    """Joint learned probing codebook + 64-beam DFT classifier (external/DLGF Beam_Classifier)."""

    def __init__(self, n_ant: int = 32, n_probes: int = 8, n_beams: int = 64):
        super().__init__()
        hid = n_ant * 5  # 160, exact external/DLGF/DL_utils.py convention
        self.prober = LearnedAnalogProber(n_ant, n_probes)
        self.head = nn.Sequential(
            nn.Linear(n_probes, hid),
            nn.ReLU(),
            nn.Linear(hid, hid),
            nn.ReLU(),
            nn.Linear(hid, n_beams),
        )

    def forward(
        self,
        h_scaled: torch.Tensor,
        noise_var_scaled: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        feats = self.prober(h_scaled, noise_var_scaled, generator=generator)
        return self.head(feats)


class DLGFModel(nn.Module):
    """Joint learned probing codebook + grid-free constant-modulus analog synthesizer."""

    def __init__(self, n_ant: int = 32, n_probes: int = 8):
        super().__init__()
        self.n_ant = n_ant
        self.inv_sqrt_m = 1.0 / math.sqrt(n_ant)
        hid = n_ant * 5  # 160, exact external/DLGF/DL_utils.py Beam_Predictor_MLP convention
        self.prober = LearnedAnalogProber(n_ant, n_probes)
        self.head = nn.Sequential(
            nn.Linear(n_probes, hid),
            nn.ReLU(),
            nn.Linear(hid, hid),
            nn.ReLU(),
            nn.Linear(hid, n_ant * 2),
        )

    def forward(
        self,
        h_scaled: torch.Tensor,
        noise_var_scaled: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        feats = self.prober(h_scaled, noise_var_scaled, generator=generator)
        out = self.head(feats)
        v = torch.complex(out[:, : self.n_ant], out[:, self.n_ant :])
        return (v / (v.abs() + EPS_ABS)) * self.inv_sqrt_m  # (N, M) constant-modulus analog beam


def normalized_bf_loss(h_scaled: torch.Tensor, w_pred: torch.Tensor) -> torch.Tensor:
    """Normalized negative beamforming gain -E[|w^H h|^2 / ||h||^2] (external/DLGF line 302)."""
    proj = torch.sum(h_scaled * w_pred.conj(), dim=1)
    bf_gain = proj.real.square() + proj.imag.square()
    h_sq = torch.sum(h_scaled.real.square() + h_scaled.imag.square(), dim=1) + EPS_POW
    return -(bf_gain / h_sq).mean()


@dataclass(frozen=True)
class TrainedDLGF:
    model: nn.Module
    delta_train: float
    train_time_s: float
    best_epoch: int
    device: str


def _prepare_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{device}' requested, but torch.cuda.is_available() is False.")
    return torch.device(device)


def fit_dlcb(
    h_train: np.ndarray,
    y_train: np.ndarray,
    h_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    delta_train: float,
    train_noise_var: float,
    n_probes: int = 8,
    n_beams: int = 64,
    lr: float = 2e-3,
    batch_size: int = 256,
    max_epochs: int = 200,
    patience: int = 25,
    seed: int = 0,
    device: str = "cuda",
) -> TrainedDLGF:
    """Train DLCB end-to-end on train with AWGN noise and early stopping on cal."""
    dev = _prepare_device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    nv_s = float(train_noise_var) / (float(delta_train) ** 2)
    htr = torch.from_numpy((h_train / delta_train).astype(np.complex64)).to(dev)
    ytr = torch.from_numpy(np.asarray(y_train, dtype=np.int64)).to(dev)
    hca = torch.from_numpy((h_cal / delta_train).astype(np.complex64)).to(dev)
    yca = torch.from_numpy(np.asarray(y_cal, dtype=np.int64)).to(dev)

    model = DLCBModel(n_ant=htr.shape[1], n_probes=n_probes, n_beams=n_beams).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator(device=dev).manual_seed(seed)

    best_loss, best_epoch, bad = float("inf"), 0, 0
    best_state: dict[str, torch.Tensor] | None = None
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(htr), generator=gen, device=dev)
        for i in range(0, len(htr), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(htr[idx], nv_s, generator=gen), ytr[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_gen = torch.Generator(device=dev).manual_seed(seed + 1000)
            val_loss = float(loss_fn(model(hca, nv_s, generator=val_gen), yca).item())
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return TrainedDLGF(model, float(delta_train), time.perf_counter() - t0, best_epoch, device)


def fit_dlgf(
    h_train: np.ndarray,
    h_cal: np.ndarray,
    *,
    delta_train: float,
    train_noise_var: float,
    n_probes: int = 8,
    lr: float = 2e-3,
    batch_size: int = 256,
    max_epochs: int = 200,
    patience: int = 25,
    seed: int = 0,
    device: str = "cuda",
) -> TrainedDLGF:
    """Train DLGF end-to-end on train (unsupervised normalized BF gain) with early stop on cal."""
    dev = _prepare_device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    nv_s = float(train_noise_var) / (float(delta_train) ** 2)
    htr = torch.from_numpy((h_train / delta_train).astype(np.complex64)).to(dev)
    hca = torch.from_numpy((h_cal / delta_train).astype(np.complex64)).to(dev)

    model = DLGFModel(n_ant=htr.shape[1], n_probes=n_probes).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator(device=dev).manual_seed(seed)

    best_loss, best_epoch, bad = float("inf"), 0, 0
    best_state: dict[str, torch.Tensor] | None = None
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(htr), generator=gen, device=dev)
        for i in range(0, len(htr), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            w_pred = model(htr[idx], nv_s, generator=gen)
            loss = normalized_bf_loss(htr[idx], w_pred)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_gen = torch.Generator(device=dev).manual_seed(seed + 1000)
            val_loss = float(normalized_bf_loss(hca, model(hca, nv_s, generator=val_gen)).item())
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return TrainedDLGF(model, float(delta_train), time.perf_counter() - t0, best_epoch, device)


@torch.no_grad()
def predict_dlcb_cuda(
    trained: TrainedDLGF,
    h_scaled_gpu: torch.Tensor,
    noise_var: float,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    dev = torch.device(trained.device)
    nv_s = float(noise_var) / (trained.delta_train**2)
    gen = torch.Generator(device=dev).manual_seed(seed)
    logits = trained.model(h_scaled_gpu, nv_s, generator=gen)
    top3 = torch.topk(logits, k=3, dim=1).indices.cpu().numpy().astype(np.int64)
    return {"chosen": top3[:, 0], "top3": top3}


@torch.no_grad()
def predict_dlgf_cuda(
    trained: TrainedDLGF,
    h_raw: np.ndarray,
    h_scaled_gpu: torch.Tensor,
    noise_var: float,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    dev = torch.device(trained.device)
    nv_s = float(noise_var) / (trained.delta_train**2)
    gen = torch.Generator(device=dev).manual_seed(seed)
    w_pred = trained.model(h_scaled_gpu, nv_s, generator=gen).cpu().numpy()
    proj = np.sum(np.asarray(h_raw, dtype=np.complex64) * w_pred.conj(), axis=1)
    ach_db = (10.0 * np.log10(np.abs(proj) ** 2 + 1e-30)).astype(np.float32)
    return {"achieved_gain_db": ach_db}
