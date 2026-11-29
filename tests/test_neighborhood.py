"""Unit tests for KNN neighborhood construction, softmax weights, and n_eff."""

from __future__ import annotations

import numpy as np

from src.neighborhood import build_knn_neighborhood, select_best_tau_on_validation


def test_knn_weights_and_neff_limits():
    rng = np.random.default_rng(10)
    dists = rng.uniform(0.1, 5.0, size=(15, 50))

    nb = build_knn_neighborhood(dists, k=10, tau=0.5)
    assert nb.indices.shape == (15, 10)
    assert np.allclose(nb.weights.sum(axis=1), 1.0, atol=1e-10)
    assert np.all(nb.weights >= 0.0)
    assert np.all(np.diff(nb.distances, axis=1) >= -1e-12)
    assert np.all((nb.n_eff >= 1.0 - 1e-9) & (nb.n_eff <= 10.0 + 1e-9))

    # Very large tau -> nearly uniform weights -> n_eff close to K
    nb_hi = build_knn_neighborhood(dists, k=10, tau=1e4)
    assert np.allclose(nb_hi.n_eff, 10.0, atol=1e-2)

    # Very small tau -> concentrated on nearest neighbor -> n_eff close to 1
    nb_lo = build_knn_neighborhood(dists, k=10, tau=1e-4)
    assert np.allclose(nb_lo.n_eff, 1.0, atol=1e-2)


def test_select_best_tau_prefers_sharp_when_nearest_is_exact():
    n_val, n_ref, H, D = 20, 40, 4, 2
    rng = np.random.default_rng(21)
    ref_fut = rng.standard_normal((n_ref, H, D)).astype(np.float32)
    # Construct val queries whose nearest neighbor (index i) has exact matching future,
    # while farther neighbors have large random future errors
    val_fut = ref_fut[:n_val].copy()
    val_dists = np.full((n_val, n_ref), 5.0, dtype=np.float64)
    for i in range(n_val):
        val_dists[i, i] = 0.01

    best_tau, scores = select_best_tau_on_validation(
        val_dists, val_fut, ref_fut, k=10, tau_candidates=[0.1, 0.3, 0.6, 1.0]
    )
    assert best_tau == 0.1
    assert scores[0.1] < scores[1.0]
