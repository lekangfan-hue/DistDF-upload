"""Phase 5 independent statistical analysis (seed-level paired tests, Holm correction, hierarchical bootstrap)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from experiments.mvp1_1.src.statistical_tests import (
    hierarchical_bootstrap_diff_ci,
    holm_bonferroni_correction,
    mean_std_t_ci,
    paired_bootstrap_inference,
)


SCENARIO_ORDER = [
    "scenario_a_mean",
    "scenario_b_variance",
    "scenario_c_correlation",
    "scenario_d_tails",
]
METHOD_ORDER = [
    "euclidean",
    "stft",
    "concat_euclidean",
    "mse_metric",
    "es_metric",
    "posterior_oracle",
]


def run_reevaluation_statistical_analysis(
    cfg: Dict[str, Any],
    repo_root: Path,
    out_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Independently read reeval_per_seed.csv & reeval_per_query.csv and compute all statistical tests."""
    re_dir = out_dir / "re_evaluation"
    per_seed = pd.read_csv(re_dir / "reeval_per_seed.csv")
    per_query = pd.read_csv(re_dir / "reeval_per_query.csv")
    neff_ctrl = pd.read_csv(re_dir / "reeval_neff_control.csv")

    stat_cfg = cfg["statistics"]
    ci_level = float(stat_cfg.get("confidence_level", 0.95))
    n_boot = int(stat_cfg.get("bootstrap_resamples", 10000))
    n_hboot = int(stat_cfg.get("hierarchical_bootstrap_resamples", 2000))
    boot_seed = int(stat_cfg.get("bootstrap_seed", 20261205))

    # 1. Summary table per (scenario, method)
    summary_metrics = [
        "local_sw2",
        "local_sw2_matched_neff100",
        "local_sw2_matched_neff300",
        "distance_spearman",
        "recall_at_10",
        "recall_at_30",
        "recall_at_50",
        "jaccard_at_10",
        "jaccard_at_30",
        "jaccard_at_50",
        "n_eff_mean",
    ]
    sum_rows: List[Dict[str, Any]] = []
    for sc in SCENARIO_ORDER:
        for m in METHOD_ORDER:
            sub = per_seed[(per_seed["scenario"] == sc) & (per_seed["method"] == m)].sort_values("seed")
            if sub.empty:
                continue
            row: Dict[str, Any] = {
                "scenario": sc,
                "method": m,
                "n_seeds": len(sub),
                "M": int(sub["M"].iloc[0]),
                "L": int(sub["L"].iloc[0]),
                "selected_tau_mode": float(sub["selected_tau"].mode().iloc[0]),
            }
            for col in summary_metrics:
                mean, sd, lo, hi = mean_std_t_ci(sub[col].values, ci_level=ci_level)
                row[f"{col}_mean"] = mean
                row[f"{col}_std"] = sd
                row[f"{col}_ci95_low"] = lo
                row[f"{col}_ci95_high"] = hi
            sum_rows.append(row)
    summary_df = pd.DataFrame(sum_rows)
    summary_df.to_csv(re_dir / "reeval_summary.csv", index=False)

    # 2. Paired statistical tests across primary pairs & endpoints with Holm correction
    pairs = [tuple(p) for p in stat_cfg["primary_pairs"]]
    endpoints = [
        ("local_sw2", True, True),
        ("distance_spearman", False, True),
        ("recall_at_30", False, True),
        ("jaccard_at_30", False, True),
        ("local_sw2_matched_neff100", True, False),
        ("local_sw2_matched_neff300", True, False),
    ]

    paired_rows: List[Dict[str, Any]] = []
    for sc in SCENARIO_ORDER:
        sub = per_seed[per_seed["scenario"] == sc]
        for metric_col, lower_better, is_primary_metric in endpoints:
            for m_a, m_b in pairs:
                dfa = sub[sub["method"] == m_a].sort_values("seed")
                dfb = sub[sub["method"] == m_b].sort_values("seed")
                assert list(dfa["seed"]) == list(dfb["seed"]), f"Seed mismatch {sc} {m_a} vs {m_b}"
                res = paired_bootstrap_inference(
                    dfa[metric_col].values,
                    dfb[metric_col].values,
                    lower_is_better=lower_better,
                    n_resamples=n_boot,
                    seed=boot_seed,
                    ci_level=ci_level,
                )
                row = {
                    "scenario": sc,
                    "metric": metric_col,
                    "method_a": m_a,
                    "method_b": m_b,
                    "lower_is_better": lower_better,
                    "is_primary_endpoint": is_primary_metric,
                    **res,
                }
                # Two-level hierarchical query-level bootstrap (clearly separated from seed-level inference)
                if metric_col in ("local_sw2", "distance_spearman", "recall_at_30"):
                    hm, hlo, hhi = hierarchical_bootstrap_diff_ci(
                        per_query, sc, m_a, m_b, metric_col, n_resamples=n_hboot, seed=boot_seed, ci_level=ci_level
                    )
                    row["hier_boot_mean"] = hm
                    row["hier_boot_ci95_low"] = hlo
                    row["hier_boot_ci95_high"] = hhi
                else:
                    row["hier_boot_mean"] = np.nan
                    row["hier_boot_ci95_low"] = np.nan
                    row["hier_boot_ci95_high"] = np.nan
                paired_rows.append(row)

    paired_df = pd.DataFrame(paired_rows)
    # Apply Holm-Bonferroni correction per endpoint family (12 comparisons: 4 scenarios x 3 primary pairs)
    paired_df["p_value_holm_signflip"] = np.nan
    paired_df["p_value_holm_ttest"] = np.nan
    for metric_col, _, is_prim in endpoints:
        if not is_prim:
            continue
        mask = paired_df["metric"] == metric_col
        paired_df.loc[mask, "p_value_holm_signflip"] = holm_bonferroni_correction(
            paired_df.loc[mask, "p_value_signflip"].values
        )
        paired_df.loc[mask, "p_value_holm_ttest"] = holm_bonferroni_correction(
            paired_df.loc[mask, "p_value_ttest"].values
        )
    paired_df.to_csv(re_dir / "reeval_paired_tests.csv", index=False)

    # 3. Direct comparison table: MVP-1.1 (MC-SW2) vs MVP-1.2 (Analytic-SW2)
    mvp1_1_raw = pd.read_csv(repo_root / cfg["experiment"]["mvp1_1_outputs"] / "raw" / "per_seed_results.csv")
    m11 = (
        mvp1_1_raw.groupby(["scenario", "method"], as_index=False)
        .agg(
            mvp1_1_mc_sw2=("posterior_sw2", "mean"),
            mvp1_1_mc_spearman=("oracle_spearman", "mean"),
            mvp1_1_mc_recall30=("topk_recall", "mean"),
            mvp1_1_neff=("n_eff_mean", "mean"),
        )
    )
    m12 = summary_df[
        [
            "scenario",
            "method",
            "local_sw2_mean",
            "distance_spearman_mean",
            "recall_at_30_mean",
            "jaccard_at_30_mean",
            "n_eff_mean_mean",
            "local_sw2_matched_neff100_mean",
            "local_sw2_matched_neff300_mean",
        ]
    ].rename(
        columns={
            "local_sw2_mean": "mvp1_2_analytic_sw2",
            "distance_spearman_mean": "mvp1_2_analytic_spearman",
            "recall_at_30_mean": "mvp1_2_analytic_recall30",
            "jaccard_at_30_mean": "mvp1_2_analytic_jaccard30",
            "n_eff_mean_mean": "mvp1_2_neff",
        }
    )
    comp_df = m11.merge(m12, on=["scenario", "method"], how="inner")
    comp_df["sw2_delta_12_minus_11"] = comp_df["mvp1_2_analytic_sw2"] - comp_df["mvp1_1_mc_sw2"]
    comp_df["spearman_delta_12_minus_11"] = comp_df["mvp1_2_analytic_spearman"] - comp_df["mvp1_1_mc_spearman"]
    comp_df["recall30_delta_12_minus_11"] = comp_df["mvp1_2_analytic_recall30"] - comp_df["mvp1_1_mc_recall30"]
    comp_df.to_csv(re_dir / "mvp1_1_vs_mvp1_2_comparison.csv", index=False)

    return {
        "summary": summary_df,
        "paired_tests": paired_df,
        "comparison": comp_df,
        "neff_control": neff_ctrl,
    }
