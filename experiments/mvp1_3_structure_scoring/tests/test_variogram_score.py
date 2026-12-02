"""Unit tests for Variogram Score (VS) analytic moments vs quadrature & temporal sensitivity."""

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
from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import (
    build_variogram_pairs,
    centered_student_t_abs_moment,
    gaussian_abs_moment_order1,
    precompute_component_variogram_moments,
    variogram_score_divergence_matrix,
)


def test_gaussian_abs_moment_matches_numerical_integration():
    for mu, sigma in [(0.0, 1.0), (1.3, 0.7), (-2.1, 1.8)]:
        analytic = float(gaussian_abs_moment_order1(np.array([mu]), np.array([sigma]))[0])
        num, _ = quad(lambda x: abs(x) * norm.pdf(x, loc=mu, scale=sigma), -np.inf, np.inf, limit=200)
        assert abs(analytic - num) < 1e-10


@pytest.mark.parametrize("nu", [3.0, 4.0, 5.0, 8.0])
def test_centered_student_t_abs_moment_matches_numerical_integration(nu):
    scale = float(np.sqrt((nu - 2.0) / nu)) * 1.4
    analytic = float(centered_student_t_abs_moment(np.array([scale]), nu=nu, p=1.0)[0])
    num, _ = quad(lambda x: abs(x) * student_t.pdf(x, df=nu, loc=0.0, scale=scale), -np.inf, np.inf, limit=200)
    assert abs(analytic - num) < 1e-9


def test_vs_sensitive_to_scenario_c_temporal_correlation():
    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    gen_c = create_mvp1_3_generator("scenario_c_correlation", cfg["data"], hm)
    pairs = build_variogram_pairs(H=gen_c.H, C_Y=gen_c.C_Y, temporal_lags=(1, 2, 4, 8, 16), normalize_per_lag=True)
    comp_m = precompute_component_variogram_moments(gen_c, pairs, p=1.0)

    q_eye = np.eye(5, dtype=np.float64)
    d_vs, _ = variogram_score_divergence_matrix(q_eye, q_eye, comp_m, pairs.weights)
    assert np.max(np.abs(np.diag(d_vs))) < 1e-14
    assert np.max(np.abs(d_vs - d_vs.T)) < 1e-14
    # Distance must strictly increase as |rho_i - rho_j| increases from z=0 (rho=-0.7) to z=4 (rho=+0.7)
    row0 = d_vs[0]
    assert np.all(np.diff(row0) > 0.0)
