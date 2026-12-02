"""Unit tests for exact Gaussian & Student-t expected Pinball Loss and QS sensitivity."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm, t as student_t

from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
)
from experiments.mvp1_3_structure_scoring.src.scoring.quantile_score import (
    gaussian_expected_pinball_loss,
    pinball_loss,
    quantile_score_divergence_matrix,
    student_t_expected_pinball_loss,
)


@pytest.mark.parametrize("tau", [0.01, 0.10, 0.50, 0.95, 0.99])
def test_gaussian_expected_pinball_matches_numerical_integration(tau):
    mu, sigma, q = 0.6, 1.3, 1.1
    analytic = float(gaussian_expected_pinball_loss(q, mu, sigma, tau))
    num, _ = quad(lambda y: float(pinball_loss(y, q, tau)) * norm.pdf(y, loc=mu, scale=sigma), -np.inf, np.inf, limit=200)
    assert abs(analytic - num) < 1e-9


@pytest.mark.parametrize("nu", [3.0, 5.0, 8.0])
@pytest.mark.parametrize("tau", [0.05, 0.50, 0.95, 0.99])
def test_student_t_expected_pinball_matches_numerical_integration(nu, tau):
    mu = 0.0
    scale = float(np.sqrt((nu - 2.0) / nu)) * 1.2
    q = 1.7
    analytic = float(student_t_expected_pinball_loss(q, mu, scale, nu, tau))
    num, _ = quad(
        lambda y: float(pinball_loss(y, q, tau)) * student_t.pdf(y, df=nu, loc=mu, scale=scale),
        -np.inf,
        np.inf,
        limit=250,
    )
    assert abs(analytic - num) < 1e-8


def test_qs_sensitive_to_specified_quantiles():
    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    gen_d = create_mvp1_3_generator("scenario_d_tails", cfg["data"], hm)
    q_eye = np.eye(5, dtype=np.float64)
    res = quantile_score_divergence_matrix(q_eye, q_eye, gen_d, same_inputs=True)

    assert np.max(np.abs(np.diag(res.divergence))) < 1e-13
    assert np.max(np.abs(res.divergence - res.divergence.T)) < 1e-13
    # Symmetric zero-mean Scenario D has identical medians (q_0.50 = 0), so tau=0.50 divergence is ~0,
    # while tail quantiles tau=0.01 and tau=0.99 strongly separate nu=3 (state 0) vs Gaussian (state 4).
    assert np.max(res.per_tau_divergences[0.50]) < 1e-12
    assert res.per_tau_divergences[0.99][0, 4] > 5e-4
    assert res.per_tau_divergences[0.01][0, 4] > 5e-4
    assert res.per_tau_divergences[0.99][0, 4] > 1e6 * max(1e-15, float(np.max(res.per_tau_divergences[0.50])))
