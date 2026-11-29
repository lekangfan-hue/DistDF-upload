"""Unit tests for Energy Score and weighted Oracle Sliced Wasserstein-2."""

from __future__ import annotations

import numpy as np
import torch

from src.evaluation_metrics import (
    compute_energy_score_batch,
    compute_oracle_sliced_wasserstein2,
    exact_weighted_1d_w2_sq,
    weighted_1d_quantiles,
)
from src.metric_learning import differentiable_energy_score
from src.oracle_distribution import sample_unit_projections


def test_energy_score_torch_matches_numpy_and_is_proper():
    rng = np.random.default_rng(42)
    nf = rng.standard_normal((16, 12, 6, 2)).astype(np.float32)
    raw_w = rng.uniform(0.1, 1.0, size=(16, 12))
    w = (raw_w / raw_w.sum(axis=1, keepdims=True)).astype(np.float32)
    tf = rng.standard_normal((16, 6, 2)).astype(np.float32)

    es_np = compute_energy_score_batch(nf, w, tf)
    es_torch = differentiable_energy_score(
        torch.tensor(nf.reshape(16, 12, -1)),
        torch.tensor(w),
        torch.tensor(tf.reshape(16, -1)),
    ).numpy()
    assert np.allclose(es_np, es_torch, atol=1e-4)

    # Proper scoring rule check: samples from N(0, I) score better than shifted N(2, I)
    n_q = 400
    y_true = rng.standard_normal((n_q, 4))
    p_good = rng.standard_normal((n_q, 30, 4))
    p_bad = p_good + 2.0
    w_unif = np.full((n_q, 30), 1.0 / 30.0)
    assert compute_energy_score_batch(p_good, w_unif, y_true).mean() < compute_energy_score_batch(
        p_bad, w_unif, y_true
    ).mean()


def test_weighted_1d_w2_matches_exact_analytical_and_uses_weights():
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 1.0, size=25)
    wx = rng.dirichlet(np.ones(25))
    y = rng.normal(0.5, 1.4, size=200)
    wy = np.full(200, 1.0 / 200.0)

    exact = exact_weighted_1d_w2_sq(x, wx, y, wy)
    u_grid = (np.arange(512) + 0.5) / 512.0
    qx = weighted_1d_quantiles(x, wx, u_grid)
    qy = weighted_1d_quantiles(y, wy, u_grid)
    approx = float(np.mean((qx - qy) ** 2))
    assert abs(approx - exact) < 1e-2

    # Ensure SW2 respects non-uniform weights (not ignoring local weights)
    # 2 neighbors: neighbor 0 matches Oracle centered at 0; neighbor 1 is far at +10
    nb_fut = np.zeros((1, 2, 4, 2), dtype=np.float32)
    nb_fut[0, 1, :, :] = 10.0
    oracle = rng.normal(0.0, 0.05, size=(1, 128, 4, 2)).astype(np.float32)
    proj = sample_unit_projections(64, 8, rng)

    w_good = np.array([[0.99, 0.01]])
    w_bad = np.array([[0.01, 0.99]])
    sw2_good, sw2_sq_good = compute_oracle_sliced_wasserstein2(nb_fut, w_good, oracle, proj, quantile_points=256)
    sw2_bad, sw2_sq_bad = compute_oracle_sliced_wasserstein2(nb_fut, w_bad, oracle, proj, quantile_points=256)

    assert np.allclose(sw2_good ** 2, sw2_sq_good, atol=1e-10)
    assert sw2_good[0] < 0.2 * sw2_bad[0]
