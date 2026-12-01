"""Unit tests for vectorized float64 bisection quantile inversion."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.mvp1_1.src.data_generators import (
    build_calibrated_history_model,
    create_scenario_generator,
)
from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_2_oracle_validation.src.analytic_sliced_wasserstein import make_quantile_grid
from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    build_projected_scenario_params,
    component_1d_quantile,
    generate_nested_projections,
    projected_mixture_cdf,
)
from experiments.mvp1_2_oracle_validation.src.posterior_quantile import (
    _bisect_general_3d_chunk,
    _bisect_general_3d_chunk_gpu_gaussian,
    invert_projected_mixture_quantiles,
)


@pytest.fixture(scope="module")
def mvp1_1_cfg():
    return load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")


@pytest.fixture(scope="module")
def history_model(mvp1_1_cfg):
    return build_calibrated_history_model(mvp1_1_cfg["data"])


@pytest.mark.parametrize(
    "scenario",
    ["scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails"],
)
def test_inversion_accuracy_under_1e7_including_extreme_tails(mvp1_1_cfg, history_model, scenario):
    gen = create_scenario_generator(scenario, mvp1_1_cfg["data"], history_model)
    V = generate_nested_projections(16, gen.D_Y, seed=20261201)
    pp = build_projected_scenario_params(gen, V)

    q = np.array(
        [
            [0.6, 0.1, 0.1, 0.1, 0.1],
            [0.05, 0.05, 0.1, 0.2, 0.6],
            [0.2, 0.2, 0.2, 0.2, 0.2],
            [1.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    u_test = np.concatenate(([0.005, 0.01, 0.05], make_quantile_grid(32), [0.95, 0.99, 0.995]))
    res = invert_projected_mixture_quantiles(q, pp, u_test, n_iterations=40, cdf_tolerance=1e-7)

    assert np.all(np.isfinite(res.quantiles))
    assert res.max_cdf_error < 1e-7

    # Independent CDF residual check
    cdf_check = projected_mixture_cdf(res.quantiles, q, V, pp)
    assert np.max(np.abs(cdf_check - u_test[None, None, :])) < 1e-7

    # One-hot row 3 must recover exact component 0 quantiles
    comp0_exact = component_1d_quantile(u_test[None, :], pp.means[0][:, None], pp.scales[0][:, None], pp.nus[0])
    assert np.allclose(res.quantiles[3], comp0_exact, atol=1e-6)


@pytest.mark.parametrize("scenario", ["scenario_b_variance", "scenario_d_tails"])
def test_scale_factored_inversion_matches_general_3d_exact(mvp1_1_cfg, history_model, scenario):
    gen = create_scenario_generator(scenario, mvp1_1_cfg["data"], history_model)
    V = generate_nested_projections(8, gen.D_Y, seed=99)
    pp = build_projected_scenario_params(gen, V)
    assert pp.is_scale_factorable

    q = np.array([[0.3, 0.2, 0.1, 0.15, 0.25], [0.05, 0.05, 0.1, 0.3, 0.5]], dtype=np.float64)
    u = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], dtype=np.float64)

    res_fast = invert_projected_mixture_quantiles(q, pp, u, n_iterations=45, cdf_tolerance=1e-9, use_scale_factorization=True)
    res_full = invert_projected_mixture_quantiles(q, pp, u, n_iterations=45, cdf_tolerance=1e-9, use_scale_factorization=False)
    assert res_fast.used_scale_factorization
    assert not res_full.used_scale_factorization
    assert np.allclose(res_fast.quantiles, res_full.quantiles, atol=1e-10)


@pytest.mark.parametrize("scenario", ["scenario_a_mean", "scenario_c_correlation"])
def test_gpu_float64_bisection_matches_cpu_exact(mvp1_1_cfg, history_model, scenario):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    gen = create_scenario_generator(scenario, mvp1_1_cfg["data"], history_model)
    V = generate_nested_projections(16, gen.D_Y, seed=123)
    pp = build_projected_scenario_params(gen, V)
    u = make_quantile_grid(32)
    q = np.array([[0.4, 0.25, 0.15, 0.1, 0.1], [0.05, 0.1, 0.2, 0.3, 0.35]], dtype=np.float64)

    comp_q = np.stack(
        [component_1d_quantile(u[None, :], pp.means[k][:, None], pp.scales[k][:, None], pp.nus[k]) for k in range(5)],
        axis=0,
    )
    comp_lo = np.min(comp_q, axis=0)
    comp_hi = np.max(comp_q, axis=0)

    q_cpu, err_cpu, _, _ = _bisect_general_3d_chunk(q, pp, u, comp_lo, comp_hi, 40, 1e-7, allow_gpu=False)
    q_gpu, err_gpu, _, _ = _bisect_general_3d_chunk_gpu_gaussian(q, pp, u, comp_lo, comp_hi, 40, 1e-7)

    assert err_cpu < 1e-7 and err_gpu < 1e-7
    assert np.allclose(q_cpu, q_gpu, atol=1e-11)
