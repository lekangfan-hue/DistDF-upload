"""Unit tests for all four distance metrics and PyTorch/NumPy equivalence."""

from __future__ import annotations

import numpy as np
import torch

from src.distance_metrics import (
    compute_concat_euclidean_distance,
    compute_distance_matrix,
    compute_euclidean_distance,
    compute_stft_distance,
)
from src.feature_extractor import FeatureBundle
from src.metric_learning import TwoLevelDiagonalMetric


def _dummy_bundle(n: int, d_t: int, d_f: int, seed: int) -> FeatureBundle:
    rng = np.random.default_rng(seed)
    return FeatureBundle(
        time_features=rng.standard_normal((n, d_t)).astype(np.float32),
        freq_features=rng.standard_normal((n, d_f)).astype(np.float32),
        history_shape=(d_t // 2, 2),
        stft_shape=(2, 9, d_f // 18),
        stft_freqs=np.linspace(0, 0.5, 9),
        stft_times=np.arange(d_f // 18, dtype=float),
    )


def test_distance_properties_and_concat_formula():
    q = _dummy_bundle(12, 128, 162, seed=1)
    r = _dummy_bundle(20, 128, 162, seed=2)

    d_e = compute_euclidean_distance(q.time_features, r.time_features)
    d_f = compute_stft_distance(q.freq_features, r.freq_features)
    d_c = compute_concat_euclidean_distance(q.time_features, q.freq_features, r.time_features, r.freq_features)

    assert d_e.shape == (12, 20)
    assert np.all(d_e >= 0.0) and np.all(d_f >= 0.0)
    assert np.allclose(d_c, 0.5 * d_e + 0.5 * d_f, atol=1e-10)

    # Zero self-distance and symmetry
    d_self = compute_euclidean_distance(q.time_features, q.time_features)
    assert np.allclose(np.diag(d_self), 0.0, atol=1e-10)
    assert np.allclose(d_self, d_self.T, atol=1e-10)


def test_learned_metric_epoch0_matches_concat_and_torch_numpy_equivalence():
    q = _dummy_bundle(10, 128, 162, seed=3)
    r = _dummy_bundle(18, 128, 162, seed=4)

    model = TwoLevelDiagonalMetric(d_time=128, d_freq=162)
    params0 = model.export_numpy_params()
    assert abs(params0["lambda_t"] - 0.5) < 1e-6
    assert abs(params0["lambda_f"] - 0.5) < 1e-6

    d_c = compute_distance_matrix("concat_euclidean", q, r)
    d_l0 = compute_distance_matrix("future_score_learned", q, r, learned_params=params0)
    assert np.allclose(d_c, d_l0, atol=1e-6)

    # Perturb logits and check torch pairwise + knn distances match numpy
    with torch.no_grad():
        model.group_logit.fill_(0.7)
        model.alpha_t.copy_(torch.randn(128))
        model.alpha_f.copy_(torch.randn(162))

    params1 = model.export_numpy_params()
    d_np = compute_distance_matrix("future_score_learned", q, r, learned_params=params1)

    qt = torch.tensor(q.time_features)
    qf = torch.tensor(q.freq_features)
    rt = torch.tensor(r.time_features)
    rf = torch.tensor(r.freq_features)
    d_torch = model.pairwise_distances_no_grad(qt, qf, rt, rf).numpy()
    assert np.allclose(d_np, d_torch, atol=1e-4)

    _, knn_idx = torch.topk(torch.tensor(d_torch), k=5, dim=1, largest=False)
    d_knn = model.knn_distances(qt, qf, rt, rf, knn_idx).detach().numpy()
    expected_knn = np.take_along_axis(d_np, knn_idx.numpy(), axis=1)
    assert np.allclose(d_knn, expected_knn, atol=1e-4)
