"""Unit tests for Stage 6 BP-LLM (frozen GPT-2 + reprogramming + Prompt-as-Prefix)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from telecom.bpllm_model import (
    BPLLM,
    fit_bpllm,
    load_trainable_state_dict,
    predict_bpllm_horizon_cuda,
    trainable_state_dict,
)


def test_bpllm_architecture_freezing_and_pap_toggle() -> None:
    """Verify frozen GPT-2 backbone, trainable adapter count, and with/without PaP shapes."""
    x = torch.randn(4, 8, 8)
    for use_pap in (True, False):
        mdl = BPLLM(llm_layers=2, use_pap=use_pap, pretrained=False)
        assert all(not p.requires_grad for p in mdl.llm.parameters())
        assert sum(p.numel() for p in mdl.parameters() if p.requires_grad) > 0
        mdl.train()
        assert not mdl.llm.training
        assert mdl.reprogramming.training
        out = mdl(x)
        assert out.shape == (4, 4, 64)

        # Round-trip adapter checkpointing without saving frozen GPT-2
        sd = trainable_state_dict(mdl)
        assert all(not k.startswith("llm.") for k in sd)
        mdl2 = BPLLM(llm_layers=2, use_pap=use_pap, pretrained=False)
        mdl2.llm.load_state_dict(mdl.llm.state_dict())
        load_trainable_state_dict(mdl2, sd)
        mdl.eval()
        mdl2.eval()
        with torch.no_grad():
            assert torch.allclose(mdl(x), mdl2(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_bpllm_cuda_fit_and_predict_smoke() -> None:
    rng = np.random.default_rng(0)
    x_tr = rng.standard_normal((48, 8, 8)).astype(np.float32)
    y_tr = rng.integers(0, 64, size=(48, 4), dtype=np.int64)
    x_ca = rng.standard_normal((16, 8, 8)).astype(np.float32)
    y_ca = rng.integers(0, 64, size=(16, 4), dtype=np.int64)

    trained = fit_bpllm(
        x_tr,
        y_tr,
        x_ca,
        y_ca,
        llm_layers=2,
        use_pap=True,
        pretrained=False,
        batch_size=16,
        max_epochs=2,
        device="cuda",
    )
    assert trained.total_params > trained.trainable_params > 0
    assert trained.train_peak_vram_mb > 0.0

    pred = predict_bpllm_horizon_cuda(trained, torch.from_numpy(x_ca).cuda(), horizon_idx=3)
    assert pred["chosen"].shape == (16,)
    assert pred["top3"].shape == (16, 3)
    assert np.array_equal(pred["chosen"], pred["top3"][:, 0])
