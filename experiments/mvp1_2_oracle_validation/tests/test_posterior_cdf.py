"""Unit tests for analytic Gaussian & Student-t projected mixture CDFs."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from experiments.mvp1_1.src.data_generators import (
    build_calibrated_history_model,
    create_scenario_generator,
)
from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    build_projected_scenario_params,
    generate_nested_projections,
    projected_mixture_cdf,
)


@pytest.fixture(scope="module")
def mvp1_1_cfg():
    return load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")


@pytest.fixture(scope="module")
def history_model(mvp1_1_cfg):
    return build_calibrated_history_model(mvp1_1_cfg["data"])


def test_gaussian_projection_cdf_exact_and_monotone(mvp1_1_cfg, history_model):
    gen = create_scenario_generator("scenario_a_mean", mvp1_1_cfg["data"], history_model)
    v = generate_nested_projections(4, gen.D_Y, seed=42)[0]
    pp = build_projected_scenario_params(gen, v)

    grid = np.linspace(-10.0, 10.0, 201)
    q = np.array([0.1, 0.25, 0.3, 0.2, 0.15], dtype=np.float64)
    cdf = projected_mixture_cdf(grid, q, v, pp)

    # Independent reference via scipy.stats.norm.cdf
    ref = np.zeros_like(grid)
    for k in range(5):
        mu_v = float(v @ gen.component_means[k])
        std_v = float(np.sqrt(v @ gen.component_covs[k] @ v))
        ref += q[k] * norm.cdf((grid - mu_v) / std_v)

    assert np.allclose(cdf, ref, atol=1e-13)
    assert np.all(np.diff(cdf) >= -1e-15)
    assert cdf[0] < 1e-4 and cdf[-1] > 1.0 - 1e-4


@pytest.mark.parametrize(
    "scenario",
    ["scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails"],
)
def test_projected_mixture_cdf_matches_large_monte_carlo(mvp1_1_cfg, history_model, scenario):
    gen = create_scenario_generator(scenario, mvp1_1_cfg["data"], history_model)
    v = generate_nested_projections(2, gen.D_Y, seed=123)[0]
    q = np.array([0.35, 0.10, 0.20, 0.15, 0.20], dtype=np.float64)

    rng = np.random.default_rng(777)
    n_mc = 60000
    comp_counts = rng.multinomial(n_mc, q)
    draws = []
    for k, cnt in enumerate(comp_counts):
        if cnt > 0:
            y_k = gen.sample_component(k, int(cnt), rng)
            draws.append(y_k @ v)
    proj_mc = np.concatenate(draws)

    eval_pts = np.array([-2.5, -1.0, 0.0, 1.0, 2.5], dtype=np.float64)
    emp_cdf = np.array([np.mean(proj_mc <= t) for t in eval_pts])
    ana_cdf = projected_mixture_cdf(eval_pts, q, v, gen)
    assert np.allclose(ana_cdf, emp_cdf, atol=0.01)
