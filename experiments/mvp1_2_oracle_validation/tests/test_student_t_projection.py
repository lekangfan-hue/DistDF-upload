"""Critical verification of covariance-standardized Student-t projection scale formula.

Prevents the classic bug of treating Cov(Y) = Sigma_0 directly as the Student-t scale matrix.
For Y = sqrt((nu - 2) / chi2_nu) * L Z with L L^T = Sigma_0:
    Cov(Y) = Sigma_0,
    v^T Y ~ t_nu(0, scale = sqrt(((nu - 2) / nu) * (v^T Sigma_0 v))).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr, stdtr

from experiments.mvp1_1.src.data_generators import (
    build_calibrated_history_model,
    create_scenario_generator,
)
from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    build_projected_scenario_params,
    generate_nested_projections,
)
from experiments.mvp1_2_oracle_validation.src.posterior_quantile import (
    invert_projected_mixture_quantiles,
)


def test_student_t_projection_scale_not_equal_to_std_and_matches_mc():
    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    gen = create_scenario_generator("scenario_d_tails", cfg["data"], hm)

    v = generate_nested_projections(4, gen.D_Y, seed=20261201)[0]
    pp = build_projected_scenario_params(gen, v)

    # State 0 is nu = 3; state 4 is Gaussian (nu = None)
    sigma_v = float(np.sqrt(v @ gen.base_cov @ v))
    expected_scale_nu3 = np.sqrt((3.0 - 2.0) / 3.0) * sigma_v
    assert np.isclose(pp.cov_stds[0, 0], sigma_v, rtol=1e-12)
    assert np.isclose(pp.scales[0, 0], expected_scale_nu3, rtol=1e-12)
    # Explicitly ensure scale != std for finite nu=3
    assert pp.scales[0, 0] < 0.6 * pp.cov_stds[0, 0]
    # Gaussian limit state 4: scale == std
    assert pp.nus[4] is None
    assert np.isclose(pp.scales[4, 0], sigma_v, rtol=1e-12)

    # Large-sample empirical verification against 200,000 draws of v^T Y | z=0 (nu=3)
    rng = np.random.default_rng(314159)
    proj_draws = gen.sample_component(0, 200000, rng) @ v
    test_pts = np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0]) * sigma_v
    emp_cdf = np.array([np.mean(proj_draws <= t) for t in test_pts])

    correct_cdf = stdtr(3.0, test_pts / expected_scale_nu3)
    wrong_cdf_using_std_as_scale = stdtr(3.0, test_pts / sigma_v)

    assert np.max(np.abs(correct_cdf - emp_cdf)) < 0.005
    # Using std directly as Student-t scale causes huge error (> 0.08)!
    assert np.max(np.abs(wrong_cdf_using_std_as_scale - emp_cdf)) > 0.08

    # Verify Gaussian limit matches ndtr identically
    g_draws = gen.sample_component(4, 100000, rng) @ v
    emp_g = np.array([np.mean(g_draws <= t) for t in test_pts])
    assert np.max(np.abs(ndtr(test_pts / sigma_v) - emp_g)) < 0.006


def test_student_t_tail_quantiles_monotone_in_nu_while_cov_identical():
    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    gen = create_scenario_generator("scenario_d_tails", cfg["data"], hm)

    V = generate_nested_projections(16, gen.D_Y, seed=20261201)
    pp = build_projected_scenario_params(gen, V)
    # Identical projected std across all 5 states
    for k in range(1, 5):
        assert np.allclose(pp.cov_stds[k], pp.cov_stds[0], atol=1e-12)

    # Pure component 0.99 quantiles: all finite nu exceed Gaussian limit, and extreme tail (0.995) is strictly decreasing in nu
    inv = invert_projected_mixture_quantiles(np.eye(5), pp, np.array([0.01, 0.99, 0.995]), n_iterations=40)
    q99 = inv.quantiles[:, :, 1].mean(axis=1)   # (5,)
    q995 = inv.quantiles[:, :, 2].mean(axis=1)  # (5,)
    # All finite Student-t states have heavier 0.99 tail than Gaussian limit (state 4)
    assert np.all(q99[:4] > q99[4] + 0.15), f"Expected all finite nu q99 > Gaussian q99, got {q99}"
    # Beyond the unit-variance t3/t4 crossover (~0.991), 0.995 quantile strictly decreases with nu
    assert np.all(np.diff(q995) < -0.05), f"Expected strictly decreasing 0.995 quantiles across nu, got {q995}"
