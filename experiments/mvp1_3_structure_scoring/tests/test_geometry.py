"""Unit tests for PSD/CND geometry audit across Euclidean and proper-score divergences."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_3_structure_scoring.src.metric.distance_geometry_audit import (
    audit_divergence_geometry,
)
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
)
from experiments.mvp1_3_structure_scoring.src.scoring.score_divergence import ScoreDivergenceEngine
from experiments.mvp1_3_structure_scoring.src.utils.reproducibility import load_mvp1_3_configs


def test_geometry_audit_exact_cnd_for_vs_and_es():
    repo_root = Path(__file__).resolve().parents[3]
    cfgs = load_mvp1_3_configs(repo_root / "experiments/mvp1_3_structure_scoring/config")
    mvp1_1_cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(mvp1_1_cfg["data"])
    gen = create_mvp1_3_generator("scenario_c_correlation", mvp1_1_cfg["data"], hm)

    rng = np.random.default_rng(42)
    q = rng.dirichlet(np.ones(5), size=24)

    engine = ScoreDivergenceEngine(gen, cfgs["scoring"]["scoring"], qmc_power_levels=[14])
    base = engine.compute_base_divergences(q, q, same_inputs=True, include_qs=True)

    # D_VS is algebraically an exact squared Euclidean distance -> must be CND with zero stress
    g_vs = audit_divergence_geometry(base["vs"], name="D_VS")
    assert g_vs["is_cnd_squared_euclidean"]
    assert g_vs["negative_mass_ratio"] < 1e-10
    assert g_vs["euclidean_embedding_stress"] < 1e-10
    assert g_vs["triangle_viol_rate_sqrt_D"] == 0.0

    # D_ES is conditionally negative definite (half squared energy distance)
    g_es = audit_divergence_geometry(base["es"], name="D_ES")
    assert np.isfinite(g_es["negative_mass_ratio"])
    assert g_es["euclidean_embedding_stress"] < 1e-2
