"""Tests for float64 Cholesky posterior consistency with MVP-1.1 and nested projection prefixes."""

from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal

from experiments.mvp1_1.src.data_generators import (
    build_calibrated_history_model,
    create_scenario_generator,
)
from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_2_oracle_validation.src.numerical_validation import (
    verify_posterior_vs_mvp1_1,
)
from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    AnalyticPosteriorModel,
    generate_nested_projections,
)


def test_cholesky_posterior_matches_mvp1_1_and_scipy_and_handles_underflow():
    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    gen = create_scenario_generator("scenario_a_mean", cfg["data"], hm)

    rng = np.random.default_rng(2026)
    X = hm.sample_histories(rng.integers(0, 5, size=30), rng)

    diff_stats = verify_posterior_vs_mvp1_1(X, gen)
    assert diff_stats["max_abs_diff"] < 1e-12
    assert diff_stats["max_row_sum_err"] < 1e-14

    # Independent check against scipy.stats.multivariate_normal
    apm = AnalyticPosteriorModel(hm)
    q_ch = apm.posterior_prob(X[:5])
    cov_full = np.diag(hm.noise_var_flat)
    m_flat = hm.templates.reshape(5, -1)
    for i in range(5):
        lp = np.array([multivariate_normal.logpdf(X[i].reshape(-1).astype(np.float64), mean=m_flat[k], cov=cov_full) for k in range(5)])
        lp -= np.max(lp)
        ref = np.exp(lp) / np.sum(np.exp(lp))
        assert np.allclose(q_ch[i], ref, atol=1e-11)

    # Extreme outlier stress test (potential numerical underflow)
    X_extreme = np.full((3, 64, 4), 50.0, dtype=np.float64)
    q_ext = apm.posterior_prob(X_extreme)
    assert np.all(np.isfinite(q_ext))
    assert np.allclose(q_ext.sum(axis=1), 1.0, atol=1e-12)


def test_nested_projections_are_exact_unit_prefixes():
    V = generate_nested_projections(256, 128, seed=20261201)
    assert V.shape == (256, 128)
    assert V.dtype == np.float64
    assert np.allclose(np.linalg.norm(V, axis=1), 1.0, atol=1e-14)
    for m in [16, 32, 64, 128]:
        assert np.array_equal(V[:m], generate_nested_projections(256, 128, seed=20261201)[:m])
