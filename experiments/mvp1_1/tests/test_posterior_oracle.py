"""Numerical accuracy tests for PosteriorOracle P(Y | X)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from experiments.mvp1_1.src.data_generators import (
    build_calibrated_history_model,
    create_scenario_generator,
)
from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_1.src.posterior_oracle import PosteriorOracle


@pytest.fixture(scope="module")
def cfg():
    return load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")


@pytest.fixture(scope="module")
def history_model(cfg):
    return build_calibrated_history_model(cfg["data"])


def test_posterior_prob_matches_independent_scipy_mvn(cfg, history_model):
    gen = create_scenario_generator("scenario_a_mean", cfg["data"], history_model)
    oracle = PosteriorOracle(gen)
    rng = np.random.default_rng(77)
    states = rng.integers(0, 5, size=12)
    X = history_model.sample_histories(states, rng)

    q = oracle.posterior_prob(X)
    assert q.shape == (12, 5)
    assert np.all(np.isfinite(q))
    assert np.all(q >= 0.0)
    assert np.allclose(q.sum(axis=1), 1.0, atol=1e-12)

    # Independent verification via scipy.stats.multivariate_normal
    cov_flat = np.diag(history_model.noise_var_flat)
    templates_flat = history_model.templates.reshape(5, -1)
    for i in range(5):
        xi = X[i].reshape(-1).astype(np.float64)
        log_ps = np.array([multivariate_normal.logpdf(xi, mean=templates_flat[k], cov=cov_flat) for k in range(5)])
        log_ps -= np.max(log_ps)
        ref_q = np.exp(log_ps) / np.sum(np.exp(log_ps))
        assert np.allclose(q[i], ref_q, atol=1e-10)


def test_posterior_mean_and_total_covariance_match_mc(cfg, history_model):
    # Scenario A specifically tests the between-component mean-difference term in Sigma(X)
    gen = create_scenario_generator("scenario_a_mean", cfg["data"], history_model)
    oracle = PosteriorOracle(gen)
    rng = np.random.default_rng(88)
    X = history_model.sample_histories(np.array([0, 2, 4]), rng)

    mu_exact = oracle.posterior_mean(X).reshape(3, -1)
    cov_exact = oracle.posterior_covariance(X)

    # Verify total covariance strictly exceeds naive weighted average of Sigma_k whenever posterior is uncertain
    q = oracle.posterior_prob(X)
    naive_cov = np.einsum("nk,kij->nij", q, gen.component_covs)
    # Trace of exact cov >= trace of naive cov
    assert np.all(np.trace(cov_exact, axis1=1, axis2=2) >= np.trace(naive_cov, axis1=1, axis2=2) - 1e-8)

    # Verify against large MC draw from P(Y | X)
    mc = oracle.posterior_predictive_samples(X, n_samples=15000, rng=np.random.default_rng(99)).reshape(3, 15000, -1)
    mu_mc = mc.mean(axis=1)
    assert np.allclose(mu_exact, mu_mc, atol=0.08)
    cov_mc_0 = np.cov(mc[0], rowvar=False)
    rel_err = np.linalg.norm(cov_mc_0 - cov_exact[0], ord="fro") / np.linalg.norm(cov_exact[0], ord="fro")
    assert rel_err < 0.05


def test_analytical_posterior_quantiles_exact_for_student_t_mixture(cfg, history_model):
    gen = create_scenario_generator("scenario_d_tails", cfg["data"], history_model)
    oracle = PosteriorOracle(gen)
    rng = np.random.default_rng(123)
    X = history_model.sample_histories(np.array([0, 1, 4]), rng)

    probs = [0.01, 0.05, 0.95, 0.99]
    qs = oracle.posterior_quantiles(X, probs=probs)  # (3, 4, 32, 4)
    assert qs.shape == (3, 4, 32, 4)
    assert np.all(np.isfinite(qs))

    # Check F(q_p | X) == p to < 1e-8
    q_post = oracle.posterior_prob(X)
    m_k, v_k, nu_k = gen.component_marginal_params()
    for pi, p in enumerate(probs):
        y_val = qs[:, pi, 0, 0:1]  # (3, 1)
        cdf_val = oracle._mixture_marginal_cdf(y_val, q_post, m_k[:, :1], v_k[:, :1], nu_k)
        assert np.allclose(cdf_val, p, atol=1e-8)

    # Symmetry around 0 for Scenario D
    assert np.allclose(qs[:, 0], -qs[:, 3], atol=1e-7)
    assert np.allclose(qs[:, 1], -qs[:, 2], atol=1e-7)


def test_posterior_sw2_nonneg_symmetric_and_mc_converges(cfg, history_model):
    gen = create_scenario_generator("scenario_b_variance", cfg["data"], history_model)
    oracle = PosteriorOracle(gen)
    rng = np.random.default_rng(321)
    X = history_model.sample_histories(np.arange(5), rng)

    d = oracle.posterior_sliced_wasserstein(
        X, X, num_projections=16, num_samples=128, projection_seed=11, sample_seed_1=1, sample_seed_2=1
    )
    assert np.all(d >= 0.0)
    assert np.allclose(d, d.T, atol=1e-6)
    assert np.allclose(np.diag(d), 0.0, atol=1e-6)

    # Self-MC noise shrinks as sample size grows from 64 to 512
    d_self_64 = np.diag(
        oracle.posterior_sliced_wasserstein(X, X, num_projections=32, num_samples=64, projection_seed=7, sample_seed_1=1, sample_seed_2=2)
    ).mean()
    d_self_512 = np.diag(
        oracle.posterior_sliced_wasserstein(X, X, num_projections=32, num_samples=512, projection_seed=7, sample_seed_1=1, sample_seed_2=2)
    ).mean()
    assert d_self_512 < 0.6 * d_self_64
