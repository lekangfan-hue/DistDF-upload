"""Unit tests for Tail-weighted CRPS (TWCRPS) quadrature accuracy and tail sensitivity."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
)
from experiments.mvp1_3_structure_scoring.src.scoring.tail_weighted_crps import (
    build_twcrps_quadrature,
    twcrps_divergence_matrix,
)


def test_twcrps_quadrature_strictly_interior_and_tail_sensitive():
    quad = build_twcrps_quadrature(tail_threshold=0.10, kappa=4.0, nodes_per_interval=32)
    assert len(quad.taus) == 96
    assert np.all((quad.taus > 0.0) & (quad.taus < 1.0))
    assert abs(float(np.sum(quad.raw_dtau)) - 1.0) < 1e-14

    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    gen_d = create_mvp1_3_generator("scenario_d_tails", cfg["data"], hm)

    q_eye = np.eye(5, dtype=np.float64)
    res = twcrps_divergence_matrix(q_eye, q_eye, gen_d, quad=quad, same_inputs=True)

    assert np.max(np.abs(np.diag(res.divergence))) < 1e-13
    assert np.max(np.abs(res.divergence - res.divergence.T)) < 1e-13
    assert np.allclose(res.lower_tail_div, res.upper_tail_div, atol=1e-10)
    assert np.allclose(res.divergence, res.lower_tail_div + res.body_div + res.upper_tail_div, atol=1e-12)
    # Increasing kappa amplifies tail separation relative to kappa=0
    quad0 = build_twcrps_quadrature(tail_threshold=0.10, kappa=0.0, nodes_per_interval=32)
    res0 = twcrps_divergence_matrix(q_eye, q_eye, gen_d, quad=quad0, same_inputs=True)
    assert res.divergence[0, 4] > res0.divergence[0, 4] > 0.0
    # Lower and upper tail contributions are strictly positive for nu=3 vs Gaussian
    assert res.lower_tail_div[0, 4] > 0.0 and res.upper_tail_div[0, 4] > 0.0
