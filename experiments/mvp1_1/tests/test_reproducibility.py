"""Reproducibility test: identical config & seed yields identical outputs within tolerance."""

from __future__ import annotations

import copy
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.mvp1_1.src.experiment_runner import (
    load_mvp1_1_config,
    run_all_mvp1_1_experiments,
)


def test_end_to_end_reproducibility_same_seed():
    repo_root = Path(__file__).resolve().parents[3]
    cfg = copy.deepcopy(load_mvp1_1_config(repo_root / "experiments/mvp1_1/config/mvp1_1.yaml"))
    cfg["training"]["max_epochs"] = 5
    cfg["training"]["patience"] = 5
    cfg["evaluation"]["oracle_projection_count"] = 8
    cfg["evaluation"]["oracle_distance_samples"] = 32
    cfg["evaluation"]["posterior_eval_projections"] = 16
    cfg["evaluation"]["posterior_eval_samples"] = 64
    cfg["device"]["accelerator"] = "cpu"

    sizes = {"metric_train": 40, "reference": 30, "validation": 20, "test": 25}
    d1 = Path(tempfile.mkdtemp(prefix="mvp1_1_rep1_"))
    d2 = Path(tempfile.mkdtemp(prefix="mvp1_1_rep2_"))
    try:
        run_all_mvp1_1_experiments(cfg, repo_root, scenarios=["scenario_a_mean"], seeds=[2036], force=True, out_dir_override=d1, sizes_override=sizes, run_ablations=False)
        run_all_mvp1_1_experiments(cfg, repo_root, scenarios=["scenario_a_mean"], seeds=[2036], force=True, out_dir_override=d2, sizes_override=sizes, run_ablations=False)

        df1 = pd.read_csv(d1 / "raw" / "per_seed_results.csv").sort_values("method").reset_index(drop=True)
        df2 = pd.read_csv(d2 / "raw" / "per_seed_results.csv").sort_values("method").reset_index(drop=True)

        for col in ["posterior_sw2", "energy_score", "mean_rmse", "cov_error", "variogram_score", "tail_error", "oracle_spearman"]:
            assert np.allclose(df1[col].values, df2[col].values, atol=1e-5), f"Mismatch in {col}"
    finally:
        shutil.rmtree(d1, ignore_errors=True)
        shutil.rmtree(d2, ignore_errors=True)
