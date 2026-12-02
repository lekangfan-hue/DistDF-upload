"""Unit tests for Energy Score (ES) QMC convergence, mean/variance sensitivity, and zero self-divergence."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
)
from experiments.mvp1_3_structure_scoring.src.scoring.energy_score import (
    energy_score_divergence_matrix,
    energy_score_empirical,
    precompute_component_es_matrix_qmc,
)


@pytest.fixture(scope="module")
def base_setup():
    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    return cfg, hm


def test_es_sensitive_to_mean_and_variance_and_zero_self(base_setup):
    cfg, hm = base_setup
    for sc in ("scenario_a_mean", "scenario_b_variance"):
        gen = create_mvp1_3_generator(sc, cfg["data"], hm)
        res = precompute_component_es_matrix_qmc(
            gen, power_levels=[10, 12], n_scrambles=2, beta=1.0, batch_size=1024, seed=20261301
        )
        q_eye = np.eye(5, dtype=np.float64)
        d_mat, min_raw = energy_score_divergence_matrix(q_eye, q_eye, res.G_matrix, neg_tol=1e-6)
        assert np.max(np.abs(np.diag(d_mat))) < 1e-12
        assert np.max(np.abs(d_mat - d_mat.T)) < 1e-12
        off = d_mat[~np.eye(5, dtype=bool)]
        assert np.all(off > 0.01), f"ES must strongly distinguish states in {sc}"


def test_es_empirical_proper_score_minimum_at_true():
    rng = np.random.default_rng(7)
    y_true = rng.normal(0.0, 1.0, size=(200, 4))
    z_good = rng.normal(0.0, 1.0, size=(300, 4))
    z_bad = rng.normal(2.0, 1.0, size=(300, 4))
    w = np.full(300, 1.0 / 300.0)

    es_good = np.mean([energy_score_empirical(z_good, w, y) for y in y_true[:20]])
    es_bad = np.mean([energy_score_empirical(z_bad, w, y) for y in y_true[:20]])
    assert es_good < es_bad
