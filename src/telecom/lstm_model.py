"""Temporal LSTM beam predictor on CUDA (Class B — Step 4.4, paired with Stage 6 BP-LLM)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


class BeamLSTM(nn.Module):
    """2-layer LSTM predicting future DFT beam distributions over horizons h = 1..pred_len."""

    def __init__(
        self,
        in_dim: int = 8,
        hidden_dim: int = 128,
        num_layers: int = 2,
        pred_len: int = 4,
        n_beams: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.n_beams = n_beams
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, pred_len * n_beams)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)              # (N, L_in, H)
        last = out[:, -1, :]               # (N, H)
        return self.head(last).view(-1, self.pred_len, self.n_beams)


@dataclass(frozen=True)
class TrainedLSTM:
    model: BeamLSTM
    train_time_s: float
    best_epoch: int
    device: str


def fit_beam_lstm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    hidden_dim: int = 128,
    num_layers: int = 2,
    n_beams: int = 64,
    lr: float = 2e-3,
    batch_size: int = 256,
    max_epochs: int = 60,
    patience: int = 10,
    seed: int = 0,
    device: str = "cuda",
) -> TrainedLSTM:
    """Train BeamLSTM strictly on train trajectories with early stopping on cal."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{device}' requested for LSTM training, but CUDA unavailable.")
    dev = torch.device(device)

    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    xtr = torch.from_numpy(np.asarray(x_train, dtype=np.float32)).to(dev)
    ytr = torch.from_numpy(np.asarray(y_train, dtype=np.int64)).to(dev)
    xca = torch.from_numpy(np.asarray(x_cal, dtype=np.float32)).to(dev)
    yca = torch.from_numpy(np.asarray(y_cal, dtype=np.int64)).to(dev)

    pred_len = ytr.shape[1]
    model = BeamLSTM(
        in_dim=xtr.shape[2], hidden_dim=hidden_dim, num_layers=num_layers,
        pred_len=pred_len, n_beams=n_beams,
    ).to(dev)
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
        perm = torch.randperm(len(xtr), generator=gen, device=dev)
        for i in range(0, len(xtr), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(xtr[idx])  # (B, H, 64)
            loss = loss_fn(logits.reshape(-1, n_beams), ytr[idx].reshape(-1))
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(xca)
            val_loss = float(loss_fn(val_logits.reshape(-1, n_beams), yca.reshape(-1)).item())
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
    return TrainedLSTM(model, time.perf_counter() - t0, best_epoch, device)


@torch.no_grad()
def predict_lstm_horizon_cuda(
    trained: TrainedLSTM,
    x_gpu: torch.Tensor,
    horizon_idx: int,
) -> dict[str, np.ndarray]:
    """Predict future beam at 0-based horizon_idx (0 => h=1 step ahead, 3 => h=4 steps ahead)."""
    logits = trained.model(x_gpu)[:, horizon_idx, :]
    top3 = torch.topk(logits, k=3, dim=1).indices.cpu().numpy().astype(np.int64)
    return {"chosen": top3[:, 0], "top3": top3}
