"""Reproducibility and caching consistency tests for AnalyticSlicedWassersteinOracle."""

from __future__ import annotations

import numpy as np

from experiments.mvp1_1.src.data_generators import (
    build_calibrated_history_model,
    create_scenario_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_2_oracle_validation.src.analytic_sliced_wasserstein import (
    AnalyticSlicedWassersteinOracle,
)


def test_analytic_oracle_reproducible_and_cache_consistent():
    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    gen = create_scenario_generator("scenario_d_tails", cfg["data"], hm)
    sp = generate_mvp1_1_splits(
        gen, cfg["data"], seed=2036, sizes_override={"metric_train": 10, "reference": 15, "validation": 10, "test": 15}
    )

    o1 = AnalyticSlicedWassersteinOracle(gen, max_projections=32, projection_seed=20261201)
    o2 = AnalyticSlicedWassersteinOracle(gen, max_projections=32, projection_seed=20261201)

    d1 = o1.distance_matrix(sp["test"].histories, sp["reference"].histories, M=16, L=64, key1="t", key2="r")
    # Second call hits cache
    d1_cached = o1.distance_matrix(sp["test"].histories, sp["reference"].histories, M=16, L=64, key1="t", key2="r")
    # Independent instance
    d2 = o2.distance_matrix(sp["test"].histories, sp["reference"].histories, M=16, L=64, key1="t", key2="r")

    assert np.array_equal(d1, d1_cached)
    assert np.array_equal(d1, d2)
