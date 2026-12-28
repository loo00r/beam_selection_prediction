"""Unit tests for spatially-disjoint trajectories and CUDA BeamLSTM (Step 4.4)."""

from __future__ import annotations

import numpy as np
import torch

from telecom.codebook import build_dft_codebook
from telecom.dataset import load_benchmark_data
from telecom.evaluator import count_parameters
from telecom.lstm_model import fit_beam_lstm, predict_lstm_horizon_cuda
from telecom.trajectories import build_street_trajectories, extract_trajectory_features


def test_trajectories_strictly_split_disjoint_and_feature_shapes() -> None:
    ds = load_benchmark_data()
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    traj10 = build_street_trajectories(ds, seq_len=8, pred_len=4, speed_ms=10.0, dt_s=0.1)
    traj20 = build_street_trajectories(ds, seq_len=8, pred_len=4, speed_ms=20.0, dt_s=0.1)

    assert traj10["train"].shape[1] == 12 and traj20["test"].shape[1] == 12
    # Zero spatial user overlap across train / cal / test trajectories
    s_tr = set(traj10["train"].ravel().tolist())
    s_ca = set(traj10["cal"].ravel().tolist())
    s_te = set(traj10["test"].ravel().tolist())
    assert s_tr.isdisjoint(s_te) and s_ca.isdisjoint(s_te) and s_tr.isdisjoint(s_ca)
    assert np.all(ds.train_mask[traj10["train"]])
    assert np.all(ds.test_mask[traj10["test"]])

    # Verify causal feature extraction shape and circular sin^2 + cos^2 == 1
    feats, last_b = extract_trajectory_features(ds, traj10["test"][:64], w64, seq_len=8, noise_var=0.0)
    assert feats.shape == (64, 8, 8) and last_b.shape == (64,)
    assert np.allclose(feats[:, :, 0] ** 2 + feats[:, :, 1] ** 2, 1.0, atol=1e-5)
    # Noiseless last_beam at t=7 must match exact best beam at step 7
    assert np.array_equal(last_b, ds.best[traj10["test"][:64, 7]])


def test_beam_lstm_cuda_smoke() -> None:
    assert torch.cuda.is_available()
    ds = load_benchmark_data()
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    traj = build_street_trajectories(ds, seq_len=8, pred_len=4, speed_ms=10.0)

    x_tr, _ = extract_trajectory_features(ds, traj["train"][:512], w64, seq_len=8, noise_var=0.0)
    x_ca, _ = extract_trajectory_features(ds, traj["cal"][:128], w64, seq_len=8, noise_var=0.0)
    y_tr = ds.best[traj["train"][:512, 8:]]
    y_ca = ds.best[traj["cal"][:128, 8:]]

    trained = fit_beam_lstm(x_tr, y_tr, x_ca, y_ca, max_epochs=3, device="cuda")
    assert count_parameters(trained.model) > 100_000
    out = predict_lstm_horizon_cuda(trained, torch.from_numpy(x_ca).cuda(), horizon_idx=0)
    assert out["chosen"].shape == (128,) and out["top3"].shape == (128, 3)
