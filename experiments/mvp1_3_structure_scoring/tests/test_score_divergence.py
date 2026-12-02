"""Unit tests for unified score divergence API, non-negativity, symmetry, and combinations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
)
from experiments.mvp1_3_structure_scoring.src.scoring.score_divergence import (
    ScoreDivergenceEngine,
    compute_score_divergence,
)
from experiments.mvp1_3_structure_scoring.src.utils.reproducibility import load_mvp1_3_configs


def test_unified_score_divergence_properties():
    repo_root = Path(__file__).resolve().parents[3]
    cfgs = load_mvp1_3_configs(repo_root / "experiments/mvp1_3_structure_scoring/config")
    mvp1_1_cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(mvp1_1_cfg["data"])
    gen = create_mvp1_3_generator("scenario_b_variance", mvp1_1_cfg["data"], hm)

    engine = ScoreDivergenceEngine(gen, cfgs["scoring"]["scoring"], qmc_power_levels=[10, 12])
    q = np.array(
        [
            [0.7, 0.1, 0.1, 0.05, 0.05],
            [0.1, 0.6, 0.1, 0.1, 0.1],
            [0.05, 0.05, 0.1, 0.2, 0.6],
            [0.2, 0.2, 0.2, 0.2, 0.2],
        ],
        dtype=np.float64,
    )

    for st in ("es", "vs", "qs", "tw", "es_vs", "es_tw", "fcdm"):
        out = compute_score_divergence(q, q, st, cfgs["scoring"]["scoring"], engine=engine)
        assert out["valid"], f"Invalid output for {st}"
        d = out["divergence"]
        assert d.shape == (4, 4)
        assert np.all(d >= 0.0)
        assert np.max(np.abs(np.diag(d))) < 1e-10
        assert np.max(np.abs(d - d.T)) < 1e-10
