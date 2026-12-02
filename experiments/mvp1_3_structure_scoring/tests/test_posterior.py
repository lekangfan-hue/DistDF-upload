"""Unit tests for float64 Cholesky posterior inference."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior import AnalyticPosteriorModel


def test_posterior_cholesky_exact_and_underflow_safe():
    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    gen = create_mvp1_3_generator("scenario_a_mean", cfg["data"], hm)
    splits = generate_mvp1_1_splits(gen, cfg["data"], seed=2036)
    X = splits["test"].histories[:32]

    post = AnalyticPosteriorModel(hm)
    q = post.posterior_prob(X)
    q_ref = hm.posterior_prob(X)

    assert q.dtype == np.float64
    assert np.all(np.isfinite(q))
    assert np.all(q >= 0.0)
    assert np.max(np.abs(np.sum(q, axis=1) - 1.0)) < 1e-14
    assert np.max(np.abs(q - q_ref)) < 1e-12

    # Extreme outlier test for underflow protection
    X_extreme = X[:4] * 100.0
    q_ext = post.posterior_prob(X_extreme)
    assert np.all(np.isfinite(q_ext))
    assert np.max(np.abs(np.sum(q_ext, axis=1) - 1.0)) < 1e-14
