"""Phase 4 (Section 7.6 & 15): Sample Complexity & Convergence Rate Analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_4_finite_sample.src.analysis.sample_complexity import (
    estimate_sample_complexity,
)
from experiments.mvp1_4_finite_sample.src.utils.reproducibility import (
    ensure_mvp1_4_dirs,
    load_mvp1_4_configs,
    setup_logger,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="DCLF-MVP-1.4 Phase 4 Sample Complexity Analysis")
    parser.parse_args()

    mod_root = REPO_ROOT / "experiments" / "mvp1_4_finite_sample"
    ensure_mvp1_4_dirs(mod_root)
    cfgs = load_mvp1_4_configs(mod_root / "config")
    eval_cfg = cfgs["evaluation"]["evaluation"]
    sc_cfg = eval_cfg["sample_complexity"]
    rrmse_th = float(sc_cfg["rrmse_threshold"])
    sp_th = float(sc_cfg["spearman_threshold"])

    fs_sum = pd.read_csv(mod_root / "outputs" / "finite_sample" / "finite_sample_summary.csv")
    aux_sum = pd.read_csv(mod_root / "outputs" / "finite_sample" / "finite_sample_aux_summary.csv")
    fus_sum = pd.read_csv(mod_root / "outputs" / "fusion" / "fusion_summary.csv")
    stat_dir = mod_root / "outputs" / "statistics"
    stat_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("mvp1_4_sc", mod_root / "outputs" / "logs" / "sample_complexity.log")

    # 1. Four primary scores on test_random (self-Oracle RRMSE & self-Oracle / SW2 Spearman)
    rows_scores: List[Dict[str, Any]] = []
    te_fs = fs_sum[fs_sum["eval_split"] == "test_random"]
    for (sc, score), grp in te_fs.groupby(["scenario", "score"], sort=True):
        g = grp.sort_values("n")
        res_self = estimate_sample_complexity(
            g["n"].values,
            g["rrmse_global_mean"].values,
            g["self_spearman_mean_mean"].values,
            g["rmse_global_mean"].values,
            rrmse_threshold=rrmse_th,
            spearman_threshold=sp_th,
        )
        res_sw2 = estimate_sample_complexity(
            g["n"].values,
            g["rrmse_global_mean"].values,
            g["sw2_spearman_mean_mean"].values,
            g["rmse_global_mean"].values,
            rrmse_threshold=rrmse_th,
            spearman_threshold=sp_th,
        )
        rows_scores.append(
            {
                "scenario": sc,
                "score": score,
                **res_self,
                "sw2_reached_spearman_thresh": res_sw2["reached_spearman_thresh"],
                "sw2_n_required_spearman_grid": res_sw2["n_required_spearman_grid"],
                "sw2_n_required_spearman_interp": res_sw2["n_required_spearman_interp"],
                "sw2_spearman_at_n256": res_sw2["spearman_at_n256"],
            }
        )
    sc_df = pd.DataFrame(rows_scores)
    sc_df.to_csv(stat_dir / "sample_complexity_scores.csv", index=False)

    # 2. Auxiliary regional & lag sample complexity (tw_lower, tw_body, tw_upper, vs_lag_*, qs_tau_*)
    rows_aux: List[Dict[str, Any]] = []
    for (sc, grp_name), grp in aux_sum.groupby(["scenario", "group"], sort=True):
        g = grp.sort_values("n")
        res = estimate_sample_complexity(
            g["n"].values,
            g["rrmse_global"].values,
            np.full(len(g), np.nan),
            g["rmse_global"].values,
            rrmse_threshold=rrmse_th,
            spearman_threshold=sp_th,
        )
        rows_aux.append({"scenario": sc, "group": grp_name, **res})
    pd.DataFrame(rows_aux).to_csv(stat_dir / "sample_complexity_aux.csv", index=False)

    # 3. Fusion strategies sample complexity (against SW2)
    rows_fus: List[Dict[str, Any]] = []
    te_fus = fus_sum[fus_sum["eval_split"] == "test_random"]
    for (sc, method), grp in te_fus.groupby(["scenario", "method"], sort=True):
        g = grp.sort_values("n")
        res = estimate_sample_complexity(
            g["n"].values,
            g["sw2_rrmse_global_mean"].values,
            g["sw2_spearman_mean"].values,
            g["sw2_rmse_global_mean"].values,
            rrmse_threshold=rrmse_th,
            spearman_threshold=sp_th,
        )
        rows_fus.append({"scenario": sc, "method": method, **res})
    pd.DataFrame(rows_fus).to_csv(stat_dir / "sample_complexity_fusion.csv", index=False)

    logger.info(
        "[PHASE4 SAMPLE_COMPLEXITY DONE] scores=%d | aux=%d | fusion=%d",
        len(rows_scores),
        len(rows_aux),
        len(rows_fus),
    )


if __name__ == "__main__":
    main()
