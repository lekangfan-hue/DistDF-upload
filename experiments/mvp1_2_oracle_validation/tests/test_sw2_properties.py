"""Unit tests for Analytic Sliced-Wasserstein-2 properties, scenario discrimination, and CPU/GPU parity."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.mvp1_1.src.data_generators import (
    build_calibrated_history_model,
    create_scenario_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_2_oracle_validation.src.analytic_sliced_wasserstein import (
    AnalyticSlicedWassersteinOracle,
    make_quantile_grid,
    pairwise_sw2_from_embeddings,
)
from experiments.mvp1_2_oracle_validation.src.numerical_validation import (
    verify_cpu_gpu_local_sw2_equivalence,
    verify_float32_embedding_error,
    verify_scenario_oracle_correctness,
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
def test_sw2_metric_axioms_and_all_four_scenarios_distinguishable(mvp1_1_cfg, history_model, scenario):
    gen = create_scenario_generator(scenario, mvp1_1_cfg["data"], history_model)
    oracle = AnalyticSlicedWassersteinOracle(gen, max_projections=64, projection_seed=20261201)

    splits = generate_mvp1_1_splits(
        gen, mvp1_1_cfg["data"], seed=2036, sizes_override={"metric_train": 10, "reference": 20, "validation": 10, "test": 25}
    )
    X = splits["test"].histories
    z = splits["test"].states

    rec = oracle.quantile_embedding(X, M=32, L=64)
    d = pairwise_sw2_from_embeddings(rec.embedding, rec.embedding)

    # Metric axioms: non-negativity, zero diagonal, symmetry, triangle inequality
    assert np.all(d >= 0.0)
    assert np.allclose(np.diag(d), 0.0, atol=1e-12)
    assert np.allclose(d, d.T, atol=1e-12)
    for i in range(5):
        for j in range(5):
            for k in range(5):
                assert d[i, k] <= d[i, j] + d[j, k] + 1e-10

    # Exact match between embedding norm and direct formula sqrt(mean((Q_i - Q_j)^2))
    direct_01 = float(np.sqrt(np.mean((rec.quantiles_nml[0] - rec.quantiles_nml[1]) ** 2)))
    assert abs(d[0, 1] - direct_01) < 1e-12

    # Float32 conversion error check
    f32 = verify_float32_embedding_error(rec.embedding)
    assert f32["rel_frobenius_err"] < 1e-5

    # Scenario correctness: distinct pure states must have strictly positive analytic SW2
    corr = verify_scenario_oracle_correctness(gen, oracle, X, z, M=32, L=64)
    assert corr["pure_diag_max"] < 1e-12
    assert corr["pure_offdiag_min"] > 0.005, f"{scenario} failed to separate pure states: {corr}"
    assert corr["between_state_post_sw2_mean"] > corr["within_state_post_sw2_mean"]
    assert corr["posterior_vs_single_state_sw2_mean"] > 0.0


def test_cpu_gpu_local_analytic_sw2_consistency(mvp1_1_cfg, history_model):
    gen = create_scenario_generator("scenario_c_correlation", mvp1_1_cfg["data"], history_model)
    oracle = AnalyticSlicedWassersteinOracle(gen, max_projections=32, projection_seed=20261201)
    splits = generate_mvp1_1_splits(
        gen, mvp1_1_cfg["data"], seed=2036, sizes_override={"metric_train": 10, "reference": 30, "validation": 10, "test": 15}
    )
    rec = oracle.quantile_embedding(splits["test"].histories, M=16, L=64)
    rng = np.random.default_rng(1)
    w = rng.dirichlet(np.ones(30), size=15)

    res = verify_cpu_gpu_local_sw2_equivalence(
        w, splits["reference"].futures, rec.quantiles_nml, oracle.get_projections(16), make_quantile_grid(64)
    )
    assert res["max_abs_diff"] < 1e-11
