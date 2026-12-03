"""Phase 3 (Section 9 & 15): Adaptive Score Fusion Feasibility Experiment (F0-F5).

Strictly enforces ZERO test leakage:
  - Training split ('train'): fits score scales ONLY (deployable: train pair std).
  - Calibration/Validation split ('val'): fits fusion weights & optional bias correction.
  - Test split ('test_random' primary + 'test_stratified' auxiliary): evaluation ONLY.
  - Oracle-assisted methods (F3_global_oracle_ub, F4_reliability_oracle_ub, F5_covariance_oracle_ub)
    are strictly labeled as Calibration Oracle-assisted Upper Bounds and separated from
    deployable replicate-estimated schemes (F4_reliability_feasible, F5_covariance_feasible, F5_covariance_bias_corr).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_4_finite_sample.src.analysis.confidence_intervals import (
    holm_bonferroni_adjust,
    paired_permutation_test,
    summarize_array_with_ci,
)
from experiments.mvp1_4_finite_sample.src.analysis.error_covariance import SCORE_NAMES
from experiments.mvp1_4_finite_sample.src.fusion.covariance_weight import (
    fit_f5_covariance_bias_corrected,
    fit_f5_covariance_feasible,
    fit_f5_covariance_oracle_ub,
)
from experiments.mvp1_4_finite_sample.src.fusion.equal_weight import (
    f0_es_only_weights,
    f1_equal_three_weights,
    f2_equal_four_weights,
)
from experiments.mvp1_4_finite_sample.src.fusion.fusion_evaluation import (
    apply_fusion,
    evaluate_fused_predictions,
    fit_training_scales,
)
from experiments.mvp1_4_finite_sample.src.fusion.global_weight import (
    fit_f3_global_oracle_weights,
)
from experiments.mvp1_4_finite_sample.src.fusion.reliability_weight import (
    fit_f4_reliability_feasible,
    fit_f4_reliability_oracle_ub,
)
from experiments.mvp1_4_finite_sample.src.utils.reproducibility import (
    ensure_mvp1_4_dirs,
    load_mvp1_4_configs,
    setup_logger,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="DCLF-MVP-1.4 Phase 3 Adaptive Score Fusion Feasibility")
    parser.parse_args()

    mod_root = REPO_ROOT / "experiments" / "mvp1_4_finite_sample"
    ensure_mvp1_4_dirs(mod_root)
    cfgs = load_mvp1_4_configs(mod_root / "config")
    samp_cfg = cfgs["sampling"]["sampling"]
    fus_cfg = cfgs["fusion"]["fusion"]
    eval_cfg = cfgs["evaluation"]["evaluation"]
    est_cfg = cfgs["score_estimation"]["score_estimation"]

    samples_dir = mod_root / "outputs" / "samples"
    out_dir = mod_root / "outputs" / "fusion"
    stat_dir = mod_root / "outputs" / "statistics"
    out_dir.mkdir(parents=True, exist_ok=True)
    stat_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("mvp1_4_fusion", mod_root / "outputs" / "logs" / "fusion.log")

    scenarios = list(samp_cfg["scenarios"])
    seeds = [int(s) for s in samp_cfg["seeds"]]
    fusion_ns = [int(n) for n in fus_cfg["sample_sizes_for_fusion"]]
    norm_method = str(fus_cfg["normalization"]["method"])
    norm_eps = float(fus_cfg["normalization"]["eps"])
    rel_eps = float(fus_cfg["reliability_eps"])
    ridge_eps = float(fus_cfg["covariance"]["ridge_eps"])
    top_ks = [int(k) for k in fus_cfg["top_k_list"]]
    rrmse_eps = float(est_cfg["rrmse_eps"])

    per_seed_rows: List[Dict[str, Any]] = []
    weight_rows: List[Dict[str, Any]] = []

    for sc in scenarios:
        for seed in seeds:
            ld = np.load(samples_dir / f"{sc}_seed{seed}_replicates.npz")
            sz_list = ld["sample_sizes"].tolist()

            # Training SW2 std strictly on Training split for unit-dispersion SW2 reference
            sw2_tr_scale = max(float(np.std(ld["train_sw2"], ddof=1)), norm_eps)
            val_sw2_norm = ld["val_sw2"] / sw2_tr_scale
            te_sw2_norm = ld["test_sw2"] / sw2_tr_scale
            st_sw2_norm = ld["test_strat_sw2"] / sw2_tr_scale

            for n in fusion_ns:
                ni = sz_list.index(n)
                tr_est = ld["train_est"][:, ni]
                va_est = ld["val_est"][:, ni]
                te_est = ld["test_est"][:, ni]
                st_est = ld["test_strat_est"][:, ni]

                # Fit scales strictly on Training split (ZERO Test, ZERO Oracle)
                scales = fit_training_scales(tr_est, method=norm_method, eps=norm_eps)
                va_est_n = va_est / scales[:, None, None]
                te_est_n = te_est / scales[:, None, None]
                st_est_n = st_est / scales[:, None, None]

                va_orc_n = ld["val_oracle"] / scales[:, None]
                te_orc_n = ld["test_oracle"] / scales[:, None]
                st_orc_n = ld["test_strat_oracle"] / scales[:, None]

                # Half-sample calibration estimates (n/2 >= 2) for feasible subsampling bias estimation
                half_n = n // 2
                va_half_n = (ld["val_est"][:, sz_list.index(half_n)] / scales[:, None, None]) if (half_n >= 2 and half_n in sz_list) else None

                # Fit all 9 fusion methods strictly on Calibration split
                fitted: Dict[str, Dict[str, Any]] = {
                    "F0_es_only": {"weights": f0_es_only_weights(), "bias_shift": None, "is_ub": False},
                    "F1_equal_3": {"weights": f1_equal_three_weights(), "bias_shift": None, "is_ub": False},
                    "F2_equal_4": {"weights": f2_equal_four_weights(), "bias_shift": None, "is_ub": False},
                }

                r_f3 = fit_f3_global_oracle_weights(va_est_n, val_sw2_norm)
                fitted["F3_global_oracle_ub"] = {"weights": r_f3["weights"], "bias_shift": None, "is_ub": True}

                r_f4f = fit_f4_reliability_feasible(va_est_n, va_half_n, eps=rel_eps)
                fitted["F4_reliability_feasible"] = {"weights": r_f4f["weights"], "bias_shift": None, "is_ub": False}

                r_f4o = fit_f4_reliability_oracle_ub(va_est_n, va_orc_n, eps=rel_eps)
                fitted["F4_reliability_oracle_ub"] = {"weights": r_f4o["weights"], "bias_shift": None, "is_ub": True}

                r_f5f = fit_f5_covariance_feasible(va_est_n, ridge_eps=ridge_eps)
                fitted["F5_covariance_feasible"] = {"weights": r_f5f["weights"], "bias_shift": None, "is_ub": False}

                r_f5o = fit_f5_covariance_oracle_ub(va_est_n, va_orc_n, ridge_eps=ridge_eps, use_uncentered=True)
                fitted["F5_covariance_oracle_ub"] = {"weights": r_f5o["weights"], "bias_shift": None, "is_ub": True}

                r_f5bc = fit_f5_covariance_bias_corrected(va_est_n, va_half_n, ridge_eps=ridge_eps)
                fitted["F5_covariance_bias_corr"] = {
                    "weights": r_f5bc["weights"],
                    "bias_shift": r_f5bc["bias_shift"],
                    "is_ub": False,
                }

                for m_name, spec in fitted.items():
                    w = np.asarray(spec["weights"], dtype=np.float64)
                    b_shift = spec["bias_shift"]
                    is_ub = bool(spec["is_ub"])

                    weight_rows.append(
                        {
                            "scenario": sc,
                            "seed": seed,
                            "n": int(n),
                            "method": m_name,
                            "is_oracle_assisted_ub": is_ub,
                            "w_es": float(w[0]),
                            "w_vs": float(w[1]),
                            "w_qs": float(w[2]),
                            "w_tw": float(w[3]),
                        }
                    )

                    # Evaluate on primary test_random AND auxiliary test_stratified
                    for sp_lbl, est_n, orc_n, sw2_n in [
                        ("test_random", te_est_n, te_orc_n, te_sw2_norm),
                        ("test_stratified", st_est_n, st_orc_n, st_sw2_norm),
                    ]:
                        fused_pr = apply_fusion(est_n, w, bias_shift=b_shift)
                        self_orc_p = np.tensordot(w, orc_n, axes=([0], [0]))
                        ev = evaluate_fused_predictions(
                            fused_pr,
                            test_sw2_norm_p=sw2_n,
                            test_self_oracle_p=self_orc_p,
                            top_ks=top_ks,
                            rrmse_eps=rrmse_eps,
                        )
                        per_seed_rows.append(
                            {
                                "scenario": sc,
                                "seed": seed,
                                "eval_split": sp_lbl,
                                "n": int(n),
                                "method": m_name,
                                "is_oracle_assisted_ub": is_ub,
                                "w_es": float(w[0]),
                                "w_vs": float(w[1]),
                                "w_qs": float(w[2]),
                                "w_tw": float(w[3]),
                                **ev,
                            }
                        )

        logger.info("[FUSION DONE] %s across 10 seeds x %d sample sizes", sc, len(fusion_ns))

    ps_df = pd.DataFrame(per_seed_rows)
    w_df = pd.DataFrame(weight_rows)
    ps_df.to_csv(out_dir / "fusion_per_seed.csv", index=False)
    w_df.to_csv(out_dir / "fusion_weights_per_seed.csv", index=False)

    # 10-seed summary with 95% Bootstrap CIs
    n_boot = int(eval_cfg["bootstrap_resamples"])
    b_seed = int(eval_cfg["bootstrap_seed"])
    metrics_agg = [
        "sw2_rmse_global",
        "sw2_rrmse_global",
        "sw2_spearman",
        "sw2_kendall",
        "sw2_pairwise_acc",
        "sw2_recall_at_10",
        "sw2_recall_at_30",
        "sw2_recall_at_50",
        "sw2_rep_consistency",
        "self_target_rmse",
        "self_target_var",
    ]
    sum_rows: List[Dict[str, Any]] = []
    for (sc, sp, n, m), grp in ps_df.groupby(["scenario", "eval_split", "n", "method"], sort=True):
        row: Dict[str, Any] = {
            "scenario": sc,
            "eval_split": sp,
            "n": int(n),
            "method": m,
            "is_oracle_assisted_ub": bool(grp["is_oracle_assisted_ub"].iloc[0]),
            "n_seeds": int(len(grp)),
            "w_es_mean": float(grp["w_es"].mean()),
            "w_es_std": float(grp["w_es"].std(ddof=1)),
            "w_vs_mean": float(grp["w_vs"].mean()),
            "w_vs_std": float(grp["w_vs"].std(ddof=1)),
            "w_qs_mean": float(grp["w_qs"].mean()),
            "w_qs_std": float(grp["w_qs"].std(ddof=1)),
            "w_tw_mean": float(grp["w_tw"].mean()),
            "w_tw_std": float(grp["w_tw"].std(ddof=1)),
        }
        for col in metrics_agg:
            st = summarize_array_with_ci(grp[col].values, n_resamples=n_boot, seed=b_seed)
            row[f"{col}_mean"] = st["mean"]
            row[f"{col}_std"] = st["std"]
            row[f"{col}_median"] = st["median"]
            row[f"{col}_ci95_low"] = st["ci95_low"]
            row[f"{col}_ci95_high"] = st["ci95_high"]
        sum_rows.append(row)
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(out_dir / "fusion_summary.csv", index=False)

    # Paired permutation tests + Holm adjustment on test_random
    te_df = ps_df[ps_df["eval_split"] == "test_random"]
    pt_rows: List[Dict[str, Any]] = []
    for sc in scenarios:
        for n in fusion_ns:
            sub = te_df[(te_df["scenario"] == sc) & (te_df["n"] == n)]
            for m_a, m_b in eval_cfg["primary_fusion_comparisons"]:
                ga = sub[sub["method"] == m_a].sort_values("seed")
                gb = sub[sub["method"] == m_b].sort_values("seed")
                for met in ("sw2_rmse_global", "sw2_spearman", "sw2_pairwise_acc", "sw2_recall_at_30", "self_target_rmse"):
                    va = ga[met].values
                    vb = gb[met].values
                    diff = va - vb
                    ci = summarize_array_with_ci(diff, n_resamples=n_boot, seed=b_seed)
                    pval = paired_permutation_test(va, vb, seed=b_seed)
                    pt_rows.append(
                        {
                            "scenario": sc,
                            "n": int(n),
                            "method_a": m_a,
                            "method_b": m_b,
                            "metric": met,
                            "mean_a": float(np.mean(va)),
                            "mean_b": float(np.mean(vb)),
                            "diff_a_minus_b": float(np.mean(diff)),
                            "diff_ci95_low": ci["ci95_low"],
                            "diff_ci95_high": ci["ci95_high"],
                            "p_raw": pval,
                        }
                    )
    pt_df = pd.DataFrame(pt_rows)
    pt_df["p_holm"] = np.nan
    for (sc, n, met), grp in pt_df.groupby(["scenario", "n", "metric"]):
        pt_df.loc[grp.index, "p_holm"] = holm_bonferroni_adjust(grp["p_raw"].values)
    pt_df["significant_holm_005"] = pt_df["p_holm"] < 0.05
    pt_df.to_csv(stat_dir / "fusion_paired_tests.csv", index=False)

    # Cross-scenario weight stability summary
    stab_rows = []
    for (n, m), grp in w_df.groupby(["n", "method"]):
        sc_means = grp.groupby("scenario")[["w_es", "w_vs", "w_qs", "w_tw"]].mean()
        # Mean L1 distance of scenario weights from cross-scenario centroid
        centroid = sc_means.mean(axis=0).values
        l1_disp = float(np.mean(np.sum(np.abs(sc_means.values - centroid[None, :]), axis=1)))
        within_sc_std = float(grp.groupby("scenario")[["w_es", "w_vs", "w_qs", "w_tw"]].std(ddof=1).mean().mean())
        stab_rows.append(
            {
                "n": int(n),
                "method": m,
                "cross_scenario_l1_dispersion": l1_disp,
                "within_scenario_seed_std": within_sc_std,
            }
        )
    pd.DataFrame(stab_rows).to_csv(out_dir / "fusion_weight_stability.csv", index=False)
    logger.info("[PHASE3 FUSION COMPLETE] summary_rows=%d | paired_tests=%d", len(sum_df), len(pt_df))


if __name__ == "__main__":
    main()
