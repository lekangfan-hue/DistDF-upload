"""Unit tests for projected & marginal mixture CDFs, quantile inversion, and Oracle convergence."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_sliced_wasserstein import (
    AnalyticSlicedWassersteinOracle,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior_cdf import (
    build_marginal_scenario_params,
    marginal_mixture_cdf,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior_quantile import (
    invert_marginal_mixture_quantiles,
)


@pytest.fixture(scope="module")
def base_setup():
    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    return cfg, hm


@pytest.mark.parametrize(
    "scenario",
    ["scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails", "scenario_e_corr_tails"],
)
def test_marginal_quantile_inversion_under_tolerance(base_setup, scenario):
    cfg, hm = base_setup
    gen = create_mvp1_3_generator(scenario, cfg["data"], hm)
    mp = build_marginal_scenario_params(gen)
    q = np.array([[0.5, 0.2, 0.1, 0.1, 0.1], [0.05, 0.15, 0.2, 0.3, 0.3]], dtype=np.float64)
    taus = np.array([0.005, 0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99, 0.995], dtype=np.float64)

    res = invert_marginal_mixture_quantiles(q, mp, taus, n_iterations=44, cdf_tolerance=1e-8)
    assert np.all(np.isfinite(res.quantiles))
    assert res.max_cdf_error < 1e-8

    if mp.homogeneous_across_coords:
        cdf_chk = marginal_mixture_cdf(res.quantiles[:, 0, :], q, mp, coord_idx=0)
    else:
        cdf_chk = marginal_mixture_cdf(res.quantiles, q, mp)
    assert np.max(np.abs(cdf_chk - taus)) < 1e-8


def test_oracle_convergence_across_nested_projections(base_setup):
    cfg, hm = base_setup
    gen = create_mvp1_3_generator("scenario_c_correlation", cfg["data"], hm)
    splits = generate_mvp1_1_splits(gen, cfg["data"], seed=2036)
    X_q = splits["test"].histories[:16]
    X_r = splits["reference"].histories[:24]

    oracle = AnalyticSlicedWassersteinOracle(gen, max_projections=256, projection_seed=20261201)
    d16 = oracle.distance_matrix(X_q, X_r, M=16, L=64, key1="q", key2="r")
    d128 = oracle.distance_matrix(X_q, X_r, M=128, L=64, key1="q", key2="r")
    d256 = oracle.distance_matrix(X_q, X_r, M=256, L=64, key1="q", key2="r")

    err16 = float(np.linalg.norm(d16 - d256) / np.linalg.norm(d256))
    err128 = float(np.linalg.norm(d128 - d256) / np.linalg.norm(d256))
    assert err128 < err16 and err128 < 0.06
