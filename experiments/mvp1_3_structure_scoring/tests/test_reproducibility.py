"""Unit tests for deterministic reproducibility across seeds for Oracle and scoring rules."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior import AnalyticPosteriorModel
from experiments.mvp1_3_structure_scoring.src.scoring.score_divergence import ScoreDivergenceEngine
from experiments.mvp1_3_structure_scoring.src.utils.reproducibility import load_mvp1_3_configs


def test_deterministic_reproducibility_same_seed():
    repo_root = Path(__file__).resolve().parents[3]
    cfgs = load_mvp1_3_configs(repo_root / "experiments/mvp1_3_structure_scoring/config")
    mvp1_1_cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(mvp1_1_cfg["data"])
    gen = create_mvp1_3_generator("scenario_d_tails", mvp1_1_cfg["data"], hm)

    sp1 = generate_mvp1_1_splits(gen, mvp1_1_cfg["data"], seed=2036)
    sp2 = generate_mvp1_1_splits(gen, mvp1_1_cfg["data"], seed=2036)
    assert np.array_equal(sp1["test"].histories, sp2["test"].histories)

    post = AnalyticPosteriorModel(hm)
    q = post.posterior_prob(sp1["test"].histories[:16])

    eng1 = ScoreDivergenceEngine(gen, cfgs["scoring"]["scoring"], qmc_power_levels=[11])
    eng2 = ScoreDivergenceEngine(gen, cfgs["scoring"]["scoring"], qmc_power_levels=[11])
    b1 = eng1.compute_base_divergences(q, q, same_inputs=True, include_qs=True)
    b2 = eng2.compute_base_divergences(q, q, same_inputs=True, include_qs=True)

    for k in ("es", "vs", "qs", "tw"):
        assert np.allclose(b1[k], b2[k], atol=1e-13), f"Reproducibility mismatch in {k}"
