"""Class D (Stage 6): BP-LLM (Frozen GPT-2 + Reprogramming + Prompt-as-Prefix) on CUDA.

Adapts Time-LLM / BP-LLM (external/Beam-prediction-LLM/models/TimeLLM.py, arXiv:2408.08707v2)
to the exact same spatially-disjoint trajectory benchmark shared with Class B BeamLSTM:
  input  x: (N, seq_len=8, in_dim=8) causal noisy beam + 5-neighbor dB features
  output logits: (N, pred_len=4, n_beams=64) future beam distributions (K=0 future pilots)

Uses frozen pretrained GPT-2 (openai-community/gpt2, local_files_only=True), learned text-
prototype cross-attention reprogramming, and Prompt-as-Prefix (PaP) with bf16 autocast on GPU.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from transformers import GPT2Config, GPT2Model, GPT2Tokenizer

DOMAIN_PROMPT = (
    "Beam prediction dataset is a collection of millisecond data from a multiple-input "
    "single-output system, describing the movement of beam direction over time, which "
    "typically remains constant within several time steps. Task: forecast the next 4 "
    "beam steps given the previous 8 steps."
)
TREND_SUFFIXES = (
    " Input trend: downward.",
    " Input trend: steady.",
    " Input trend: upward.",
)


class ReprogrammingLayer(nn.Module):
    """Cross-attention reprogramming from temporal patches to frozen GPT-2 text prototypes."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_llm: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        d_keys = d_model // n_heads
        self.n_heads = n_heads
        self.d_keys = d_keys
        self.query_proj = nn.Linear(d_model, d_keys * n_heads)
        self.key_proj = nn.Linear(d_llm, d_keys * n_heads)
        self.value_proj = nn.Linear(d_llm, d_keys * n_heads)
        self.out_proj = nn.Linear(d_keys * n_heads, d_llm)
        self.dropout = nn.Dropout(dropout)

    def forward(self, target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        bsz, n_patches, _ = target.shape
        n_proto = source.shape[0]
        h, e = self.n_heads, self.d_keys

        q = self.query_proj(target).view(bsz, n_patches, h, e)
        k = self.key_proj(source).view(n_proto, h, e)
        v = self.value_proj(source).view(n_proto, h, e)

        scale = 1.0 / math.sqrt(float(e))
        scores = torch.einsum("blhe,she->bhls", q, k) * scale
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.einsum("bhls,she->blhe", attn, v).reshape(bsz, n_patches, h * e)
        return self.out_proj(out)


class BPLLM(nn.Module):
    """Frozen GPT-2 + Patch Embedding + Text-Prototype Reprogramming + Prompt-as-Prefix."""

    def __init__(
        self,
        in_dim: int = 8,
        seq_len: int = 8,
        pred_len: int = 4,
        n_beams: int = 64,
        *,
        llm_layers: int = 6,
        d_model: int = 64,
        n_heads: int = 8,
        d_ff: int = 128,
        patch_len: int = 2,
        stride: int = 1,
        num_tokens: int = 200,
        dropout: float = 0.1,
        use_pap: bool = True,
        pretrained: bool = True,
        model_id: str = "openai-community/gpt2",
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_beams = n_beams
        self.use_pap = use_pap

        if pretrained:
            cfg = GPT2Config.from_pretrained(model_id, local_files_only=True)
            cfg.n_layer = llm_layers
            self.llm = GPT2Model.from_pretrained(
                model_id, config=cfg, local_files_only=True, use_kernels=False
            )
            tok = GPT2Tokenizer.from_pretrained(model_id, local_files_only=True)
        else:
            # Lightweight offline config strictly for fast unit-test architecture verification
            cfg = GPT2Config(
                vocab_size=256,
                n_positions=128,
                n_embd=64,
                n_layer=llm_layers,
                n_head=4,
                bos_token_id=0,
                eos_token_id=0,
            )
            self.llm = GPT2Model(cfg)
            tok = None

        if hasattr(self.llm, "use_kernels"):
            self.llm.use_kernels = False
        for p in self.llm.parameters():
            p.requires_grad = False
        self.llm.eval()

        self.d_llm = int(cfg.n_embd)
        self.d_ff = min(d_ff, self.d_llm)
        self.vocab_size = int(cfg.vocab_size)
        self.patch_nums = (seq_len - patch_len) // stride + 1

        self.patch_conv = nn.Conv1d(in_dim, d_model, kernel_size=patch_len, stride=stride)
        self.patch_norm = nn.LayerNorm(d_model)
        self.mapping_layer = nn.Linear(self.vocab_size, num_tokens)
        self.reprogramming = ReprogrammingLayer(d_model, n_heads, self.d_llm, dropout=dropout)

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.patch_nums * self.d_ff, pred_len * n_beams),
        )

        # Pre-tokenize Prompt-as-Prefix templates once (zero Python tokenizer overhead in forward)
        if tok is not None:
            base_ids = tok(DOMAIN_PROMPT, return_tensors="pt").input_ids[0]
            suf_list = [tok(s, return_tensors="pt").input_ids[0] for s in TREND_SUFFIXES]
            max_suf = max(len(s) for s in suf_list)
            pad_id = int(tok.eos_token_id)
            suf_mat = torch.full((3, max_suf), pad_id, dtype=torch.long)
            for i, s in enumerate(suf_list):
                suf_mat[i, : len(s)] = s
        else:
            base_ids = torch.arange(1, 17, dtype=torch.long)
            suf_mat = torch.tensor([[20, 21, 22], [23, 24, 25], [26, 27, 28]], dtype=torch.long)

        self.register_buffer("prompt_base_ids", base_ids)
        self.register_buffer("prompt_trend_ids", suf_mat)

    def train(self, mode: bool = True) -> BPLLM:
        """Toggle train/eval strictly on trainable adapters while keeping frozen GPT-2 in eval."""
        self.training = mode
        for name, child in self.named_children():
            if name != "llm":
                child.train(mode)
        self.llm.eval()
        return self

    def _build_prompt_embeds(self, x: torch.Tensor) -> torch.Tensor:
        """Build dynamic Prompt-as-Prefix embeddings conditioned on trajectory angular trend."""
        bsz = x.shape[0]
        emb_layer = self.llm.get_input_embeddings()
        # Feature index 2 is u_obs in [-1, 1]; classify trajectory slope into down/steady/up
        du = x[:, -1, 2] - x[:, 0, 2]
        trend_idx = torch.where(du < -0.02, 0, torch.where(du > 0.02, 2, 1))
        base = self.prompt_base_ids.unsqueeze(0).expand(bsz, -1)
        suf = self.prompt_trend_ids[trend_idx]
        prompt_ids = torch.cat([base, suf], dim=1)
        return emb_layer(prompt_ids)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L_in, F) -> Conv1d -> (B, P, d_model)
        patches = self.patch_conv(x.transpose(1, 2)).transpose(1, 2)
        patches = self.patch_norm(patches)

        # Project frozen vocabulary embeddings to learned text prototypes
        w_emb = self.llm.get_input_embeddings().weight  # (V, d_llm)
        prototypes = self.mapping_layer(w_emb.T).T      # (num_tokens, d_llm)
        reprog = self.reprogramming(patches, prototypes)

        if self.use_pap:
            prompt_emb = self._build_prompt_embeds(x).to(reprog.dtype)
            llm_in = torch.cat([prompt_emb, reprog], dim=1)
        else:
            llm_in = reprog

        hidden = self.llm(inputs_embeds=llm_in).last_hidden_state
        patch_out = hidden[:, -self.patch_nums :, : self.d_ff].reshape(x.shape[0], -1)
        return self.head(patch_out).view(-1, self.pred_len, self.n_beams)


@dataclass(frozen=True)
class TrainedBPLLM:
    model: BPLLM
    train_time_s: float
    train_peak_vram_mb: float
    best_epoch: int
    total_params: int
    trainable_params: int
    device: str


def fit_bpllm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    llm_layers: int = 6,
    use_pap: bool = True,
    pretrained: bool = True,
    lr: float = 1e-3,
    batch_size: int = 128,
    max_epochs: int = 25,
    patience: int = 5,
    seed: int = 0,
    device: str = "cuda",
    verbose: bool = False,
) -> TrainedBPLLM:
    """Train BP-LLM adapters strictly on train trajectories with early stopping on cal."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{device}' requested for BP-LLM training, but CUDA unavailable.")
    dev = torch.device(device)

    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    xtr = torch.from_numpy(np.asarray(x_train, dtype=np.float32)).to(dev)
    ytr = torch.from_numpy(np.asarray(y_train, dtype=np.int64)).to(dev)
    xca = torch.from_numpy(np.asarray(x_cal, dtype=np.float32)).to(dev)
    yca = torch.from_numpy(np.asarray(y_cal, dtype=np.int64)).to(dev)

    model = BPLLM(
        in_dim=xtr.shape[2],
        seq_len=xtr.shape[1],
        pred_len=ytr.shape[1],
        n_beams=64,
        llm_layers=llm_layers,
        use_pap=use_pap,
        pretrained=pretrained,
    ).to(dev)

    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_params = int(sum(p.numel() for p in trainable))

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator(device=dev).manual_seed(seed)
    use_amp = dev.type == "cuda"

    best_loss, best_epoch, bad = float("inf"), 0, 0
    best_trainable: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=gen, device=dev)
        for i in range(0, len(xtr), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xtr[idx])
                loss = loss_fn(logits.reshape(-1, 64), ytr[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for i in range(0, len(xca), batch_size):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    v_log = model(xca[i : i + batch_size])
                    v_l = loss_fn(v_log.reshape(-1, 64), yca[i : i + batch_size].reshape(-1))
                val_losses.append(float(v_l.item()) * len(v_log))
        val_loss = sum(val_losses) / max(1, len(xca))
        if verbose:
            print(f"  epoch {epoch:02d}/{max_epochs} | cal_loss={val_loss:.4f} | best={min(best_loss, val_loss):.4f} | elapsed={time.perf_counter() - t0:.1f}s", flush=True)

        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_trainable = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
                if not k.startswith("llm.")
            }
        else:
            bad += 1
            if bad >= patience:
                break

    if best_trainable is not None:
        state = model.state_dict()
        state.update(best_trainable)
        model.load_state_dict(state)
    model.eval()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2))
    else:
        peak_vram = 0.0

    return TrainedBPLLM(
        model=model,
        train_time_s=float(time.perf_counter() - t0),
        train_peak_vram_mb=peak_vram,
        best_epoch=best_epoch,
        total_params=total_params,
        trainable_params=trainable_params,
        device=device,
    )


def trainable_state_dict(model: BPLLM) -> dict[str, torch.Tensor]:
    """Extract only trainable adapter weights (omits frozen GPT-2 backbone)."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("llm.")
    }


def load_trainable_state_dict(model: BPLLM, adapter_state: dict[str, torch.Tensor]) -> None:
    """Load saved adapter weights onto a fresh BPLLM keeping the frozen GPT-2 backbone intact."""
    state = model.state_dict()
    state.update(adapter_state)
    model.load_state_dict(state)


@torch.no_grad()
def predict_bpllm_horizon_cuda(
    trained: TrainedBPLLM,
    x_gpu: torch.Tensor,
    horizon_idx: int,
    *,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Predict future beam at 0-based horizon_idx (0 => h=1, 3 => h=4) with mini-batching."""
    use_amp = x_gpu.device.type == "cuda"
    chunks = []
    for i in range(0, len(x_gpu), batch_size):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = trained.model(x_gpu[i : i + batch_size])[:, horizon_idx, :]
        chunks.append(torch.topk(logits.float(), k=3, dim=1).indices)
    top3 = torch.cat(chunks, dim=0).cpu().numpy().astype(np.int64)
    return {"chosen": top3[:, 0], "top3": top3}
