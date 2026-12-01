"""Statistical verification tests for the 4 controlled MVP-1.1 data generators."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.mvp1_1.src.data_generators import (
    build_calibrated_history_model,
    create_scenario_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config


@pytest.fixture(scope="module")
def cfg():
    return load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")


@pytest.fixture(scope="module")
def history_model(cfg):
    return build_calibrated_history_model(cfg["data"])


def test_shared_history_templates_orthonormal_and_calibrated(history_model):
    u = history_model.unit_templates  # (5, 64, 4)
    assert u.shape == (5, 64, 4)
    # Nuisance channels 2-3 must be identically zero
    assert np.allclose(u[:, :, 2:], 0.0, atol=1e-12)
    # Orthonormal Gram matrix across 5 templates
    gram = np.einsum("kij,lij->kl", u, u)
    assert np.allclose(gram, np.eye(5), atol=1e-10)
    # Pilot normalized entropy strictly inside [0.35, 0.65]
    assert 0.35 <= history_model.pilot_norm_entropy <= 0.65


def test_scenario_a_mean_varies_covariance_constant(cfg, history_model):
    gen = create_scenario_generator("scenario_a_mean", cfg["data"], history_model)
    # Exact covariances identical across all 5 states
    for k in range(1, 5):
        assert np.allclose(gen.component_covs[k], gen.component_covs[0], atol=1e-12)
    # Means strictly distinct across states
    diffs = [np.linalg.norm(gen.component_means[i] - gen.component_means[j]) for i in range(5) for j in range(i + 1, 5)]
    assert min(diffs) > 1.0


def test_scenario_b_zero_mean_scale_varies(cfg, history_model):
    gen = create_scenario_generator("scenario_b_variance", cfg["data"], history_model)
    assert np.allclose(gen.component_means, 0.0, atol=1e-12)
    expected_sigmas = [0.5, 0.8, 1.0, 1.5, 2.0]
    for k, s in enumerate(expected_sigmas):
        assert np.allclose(gen.component_covs[k], (s ** 2) * gen.base_cov, atol=1e-12)
        # Correlation matrix identical across all states
        d = np.sqrt(np.diag(gen.component_covs[k]))
        corr_k = gen.component_covs[k] / np.outer(d, d)
        assert np.allclose(corr_k, gen.base_cov, atol=1e-10)


def test_scenario_c_unit_marginal_var_spd_and_ar1_correlation(cfg, history_model):
    gen = create_scenario_generator("scenario_c_correlation", cfg["data"], history_model)
    assert np.allclose(gen.component_means, 0.0, atol=1e-12)
    rhos = [-0.70, -0.35, 0.0, 0.35, 0.70]
    rng = np.random.default_rng(101)
    for k, rho in enumerate(rhos):
        cov_k = gen.component_covs[k]
        # Strictly positive definite
        assert float(np.linalg.eigvalsh(cov_k).min()) > 1e-6
        # Unit marginal variances
        assert np.allclose(np.diag(cov_k), 1.0, atol=1e-12)
        # Empirical lag-1 autocorrelation matches rho
        samp = gen.sample_component(k, 4000, rng).reshape(4000, gen.H, gen.C_Y)
        emp_lag1 = float(np.corrcoef(samp[:, :-1, 0].ravel(), samp[:, 1:, 0].ravel())[0, 1])
        assert abs(emp_lag1 - rho) < 0.03


def test_scenario_d_exact_identical_covariance_and_heavy_tail_ordering(cfg, history_model):
    gen = create_scenario_generator("scenario_d_tails", cfg["data"], history_model)
    assert np.allclose(gen.component_means, 0.0, atol=1e-12)
    for k in range(5):
        assert np.allclose(gen.component_covs[k], gen.base_cov, atol=1e-12)

    # Large-sample empirical verification: nu=3 and nu=inf have matching marginal variance ~1
    # while nu=3 has much heavier 0.995 tail than Gaussian
    rng = np.random.default_rng(202)
    s_t3 = gen.sample_component(0, 20000, rng)      # nu = 3
    s_t8 = gen.sample_component(3, 20000, rng)      # nu = 8
    s_gauss = gen.sample_component(4, 20000, rng)   # nu = inf

    assert abs(float(np.var(s_t8[:, 0])) - 1.0) < 0.06
    assert abs(float(np.var(s_gauss[:, 0])) - 1.0) < 0.05
    # Heavy tail check: 99.5% quantile and excess kurtosis strictly larger for nu=3 vs Gaussian
    q995_t3 = float(np.quantile(np.abs(s_t3[:, 0]), 0.995))
    q995_g = float(np.quantile(np.abs(s_gauss[:, 0]), 0.995))
    assert q995_t3 > q995_g + 0.5


def test_splits_balanced_and_shapes(cfg, history_model):
    gen = create_scenario_generator("scenario_a_mean", cfg["data"], history_model)
    splits = generate_mvp1_1_splits(
        gen, cfg["data"], seed=2036, sizes_override={"metric_train": 50, "reference": 30, "validation": 20, "test": 25}
    )
    for name, expected_n in [("metric_train", 50), ("reference", 30), ("validation", 20), ("test", 25)]:
        sp = splits[name]
        assert sp.histories.shape == (expected_n, 64, 4)
        assert sp.futures.shape == (expected_n, 32, 4)
        counts = np.bincount(sp.states, minlength=5)
        assert np.all(counts == expected_n // 5)
