"""Unit tests for Class B Step 4.1 (1-NN and CUDA MLP on position and 8 probes)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from telecom.class_a import PROBES_8
from telecom.class_b import (
    confirm_candidates_with_pilots,
    fit_1nn,
    fit_torch_mlp,
    geo_features,
    predict_1nn,
    predict_mlp_on_probes,
    predict_mlp_topk,
    probe_features,
)
from telecom.codebook import build_dft_codebook
from telecom.dataset import load_benchmark_data
from telecom.evaluator import count_parameters
from telecom.pilots import measure_pilots


def test_feature_builders_and_shift_invariance() -> None:
    pos = np.array([[250.0, 500.0], [260.0, 480.0]], dtype=np.float32)
    bs = np.array([235.5, 489.5], dtype=np.float32)
    gf = geo_features(pos, bs)
    assert gf.shape == (2, 5)
    assert np.allclose(gf[:, 3] ** 2 + gf[:, 4] ** 2, 1.0, atol=1e-5)

    # Probe features must be invariant to uniform path-loss scaling
    p = np.array([[1e-12, 1e-11, 1e-13]], dtype=np.float64)
    assert np.allclose(probe_features(p), probe_features(p * 1e4), atol=1e-5)
    assert float(probe_features(p).max()) == pytest.approx(0.0)


def test_1nn_and_cuda_mlp_step41_smoke_and_topk_monotonicity() -> None:
    assert torch.cuda.is_available(), "CUDA RTX 5060 Ti required for Class B MLP tests"
    ds = load_benchmark_data()
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    tr, cal, te = ds.train_mask, ds.cal_mask, ds.test_mask

    # 1-NN on 2D position
    x_tr_pos = geo_features(ds.pos[tr], ds.bs_pos)
    x_te_pos = geo_features(ds.pos[te], ds.bs_pos)
    knn, mu, std, _ = fit_1nn(x_tr_pos, ds.best[tr])
    pred_knn = predict_1nn(knn, mu, std, x_te_pos)
    assert pred_knn.shape == (te.sum(),)

    # CUDA MLP on 8 noiseless probes (short epoch smoke test)
    x_tr_p = probe_features(measure_pilots(ds.h[tr], w64[PROBES_8], 0.0))
    x_ca_p = probe_features(measure_pilots(ds.h[cal], w64[PROBES_8], 0.0))
    trained = fit_torch_mlp(
        x_tr_p, ds.best[tr], x_ca_p, ds.best[cal], max_epochs=8, patience=5, device="cuda"
    )
    assert count_parameters(trained.model) == 8 * 128 + 128 + 128 * 128 + 128 + 128 * 64 + 64
    chosen, top3 = predict_mlp_topk(trained, x_ca_p[:64], k=3)
    assert chosen.shape == (64,) and top3.shape == (64, 3)

    # Noiseless top-k confirmation must never degrade gain relative to k=1
    out1 = predict_mlp_on_probes(trained, ds.h[te][:256], w64, 0.0, confirm_k=1)
    out3 = predict_mlp_on_probes(trained, ds.h[te][:256], w64, 0.0, confirm_k=3)
    g_sub = ds.gain_db[te][:256]
    idx = np.arange(256)
    assert np.all(g_sub[idx, out3["chosen"]] >= g_sub[idx, out1["chosen"]] - 1e-5)

    # Direct candidate confirmation check
    cands = np.tile(np.array([0, 32, 63], dtype=np.int64), (16, 1))
    picked = confirm_candidates_with_pilots(ds.h[te][:16], w64, cands, noise_var=0.0)
    expected = cands[np.arange(16), np.argmax(g_sub[:16][:, [0, 32, 63]], axis=1)]
    assert np.array_equal(picked, expected)


def test_dlcb_and_dlgf_constant_modulus_and_cuda_forward() -> None:
    from telecom.dlgf_models import fit_dlcb, fit_dlgf, predict_dlcb_cuda, predict_dlgf_cuda
    from telecom.pilots import cell_median_noise_var

    assert torch.cuda.is_available()
    ds = load_benchmark_data()
    tr, cal, te = ds.train_mask, ds.cal_mask, ds.test_mask
    nv20 = cell_median_noise_var(ds.gain_db[tr], 20.0)

    cb = fit_dlcb(
        ds.h[tr], ds.best[tr], ds.h[cal], ds.best[cal],
        delta_train=ds.delta_train, train_noise_var=nv20, n_probes=8, max_epochs=5, device="cuda",
    )
    gf = fit_dlgf(
        ds.h[tr], ds.h[cal],
        delta_train=ds.delta_train, train_noise_var=nv20, n_probes=8, max_epochs=5, device="cuda",
    )

    # Constant-modulus constraint |w_{k,n}| == 1/sqrt(32) for probing codebooks & synthesized beams
    for m in (cb.model, gf.model):
        w_p = m.prober.probing_codebook().detach().cpu().numpy()
        assert w_p.shape == (8, 32)
        assert np.allclose(np.abs(w_p), 1.0 / np.sqrt(32), atol=1e-5)

    h_te_s = torch.from_numpy((ds.h[te][:64] / ds.delta_train).astype(np.complex64)).cuda()
    out_cb = predict_dlcb_cuda(cb, h_te_s, nv20)
    out_gf = predict_dlgf_cuda(gf, ds.h[te][:64], h_te_s, nv20)
    w_gf = gf.model(h_te_s, nv20 / (ds.delta_train**2)).detach().cpu().numpy()
    assert out_cb["chosen"].shape == (64,) and out_cb["top3"].shape == (64, 3)
    assert out_gf["achieved_gain_db"].shape == (64,)
    assert np.allclose(np.abs(w_gf), 1.0 / np.sqrt(32), atol=1e-5)
    # Grid-free constant-modulus beam cannot exceed EGC upper bound
    egc_db = 10.0 * np.log10((np.sum(np.abs(ds.h[te][:64]), axis=1) ** 2) / 32.0 + 1e-30)
    assert np.all(out_gf["achieved_gain_db"] <= egc_db + 1e-3)


def test_rff_and_isomap_channel_chart_step43() -> None:
    from telecom.rff_cc import (
        fit_isomap_chart,
        fit_rff_classifier,
        predict_rff_topk,
        transform_isomap_chart,
    )

    assert torch.cuda.is_available()
    ds = load_benchmark_data()
    w64, _, _ = build_dft_codebook((32, 1), (2, 1))
    tr, cal, te = ds.train_mask, ds.cal_mask, ds.test_mask

    x_tr = probe_features(measure_pilots(ds.h[tr], w64[PROBES_8], 0.0))
    x_ca = probe_features(measure_pilots(ds.h[cal], w64[PROBES_8], 0.0))
    x_te = probe_features(measure_pilots(ds.h[te][:128], w64[PROBES_8], 0.0))

    # ISOMAP Channel Chart fitted on tiny landmark subset -> 2D pseudo-coordinates
    chart = fit_isomap_chart(x_tr, n_components=2, n_neighbors=10, max_landmarks=300, seed=0)
    z_tr = transform_isomap_chart(chart, x_tr[:300])
    z_ca = transform_isomap_chart(chart, x_ca[:100])
    z_te = transform_isomap_chart(chart, x_te)
    assert z_tr.shape == (300, 2) and z_te.shape == (128, 2)

    # RFF-Linear and RFF-MLP on CUDA
    rff_lin = fit_rff_classifier(
        z_tr, ds.best[tr][:300], z_ca, ds.best[cal][:100],
        kind="linear", n_rff=128, sigma_grid=(0.3,), max_epochs=5, device="cuda",
    )
    rff_mlp = fit_rff_classifier(
        z_tr, ds.best[tr][:300], z_ca, ds.best[cal][:100],
        kind="mlp", n_rff=64, sigma_grid=(0.3,), max_epochs=5, device="cuda",
    )
    assert count_parameters(rff_lin.model) == 256 * 64 + 64
    assert predict_rff_topk(rff_lin, z_te)["chosen"].shape == (128,)
    assert predict_rff_topk(rff_mlp, z_te)["top3"].shape == (128, 3)
