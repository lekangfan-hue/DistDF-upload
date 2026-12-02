"""Seed-level paired statistical inference (Bootstrap CI, exact sign-flip, Wilcoxon, Holm)
plus separate query-level hierarchical bootstrap for DCLF-MVP-1.3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.mvp1_1.src.statistical_tests import (
    hierarchical_bootstrap_diff_ci,
    holm_bonferroni_correction,
    mean_std_t_ci,
    paired_bootstrap_inference,
)


METHOD_ORDER_MAIN = [
    "euclidean",
    "mse_metric",
    "es_metric",
    "vs_metric",
    "tw_metric",
    "es_vs_metric",
    "es_tw_metric",
    "fcdm",
]
METHOD_ORDER_ALL = METHOD_ORDER_MAIN + ["mean_only_control", "posterior_oracle"]
SCENARIO_ORDER = [
    "scenario_a_mean",
    "scenario_b_variance",
    "scenario_c_correlation",
    "scenario_d_tails",
]


def _safe_wilcoxon_p(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, dtype=np.float64)
    if np.all(np.abs(d) < 1e-15):
        return 1.0
    try:
        res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        return float(res.pvalue)
    except Exception:
        return 1.0


def run_mvp1_3_statistical_analysis(
    exp_cfg: Dict[str, Any],
    out_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Independently read per-seed & per-query CSVs and compute all statistical tests."""
    eval_dir = out_dir / "metric_evaluation"
    stat_dir = out_dir / "statistics"
    stat_dir.mkdir(parents=True, exist_ok=True)

    per_seed = pd.read_csv(eval_dir / "eval_per_seed.csv")
    per_query = pd.read_csv(eval_dir / "eval_per_query.csv")

    stat_cfg = exp_cfg["statistics"]
    ci_level = float(stat_cfg.get("confidence_level", 0.95))
    n_boot = int(stat_cfg.get("bootstrap_resamples", 10000))
    n_hboot = int(stat_cfg.get("hierarchical_bootstrap_resamples", 2000))
    boot_seed = int(stat_cfg.get("bootstrap_seed", 20261309))

    summary_cols = [
        "distance_spearman",
        "recall_at_10",
        "recall_at_30",
        "recall_at_50",
        "jaccard_at_10",
        "jaccard_at_30",
        "jaccard_at_50",
        "local_sw2",
        "local_variogram_score",
        "local_tail_crps",
        "local_tail_crps_lower",
        "local_tail_crps_upper",
        "obs_variogram_score",
        "obs_tail_crps",
        "tail_q90_err",
        "tail_q95_err",
        "tail_q99_err",
        "coverage_90",
        "coverage_95",
        "width_90",
        "width_95",
        "extreme_event_prob_err",
        "n_eff_mean",
        "local_sw2_neff100",
        "local_sw2_neff300",
        "local_vs_neff100",
        "local_vs_neff300",
        "local_tw_neff100",
        "local_tw_neff300",
    ]
    summary_cols = [c for c in summary_cols if c in per_seed.columns]

    sum_rows: List[Dict[str, Any]] = []
    for sc in SCENARIO_ORDER:
        for m in METHOD_ORDER_ALL:
            sub = per_seed[(per_seed["scenario"] == sc) & (per_seed["method"] == m)].sort_values("seed")
            if sub.empty:
                continue
            row: Dict[str, Any] = {
                "scenario": sc,
                "method": m,
                "n_seeds": len(sub),
                "selected_tau_mode": float(sub["selected_tau"].mode().iloc[0]),
            }
            for col in summary_cols:
                vals = sub[col].values
                mean, sd, lo, hi = mean_std_t_ci(vals, ci_level=ci_level)
                row[f"{col}_mean"] = mean
                row[f"{col}_std"] = sd
                row[f"{col}_median"] = float(np.median(vals))
                row[f"{col}_ci95_low"] = lo
                row[f"{col}_ci95_high"] = hi
            sum_rows.append(row)
    summary_df = pd.DataFrame(sum_rows)
    summary_df.to_csv(stat_dir / "metric_summary.csv", index=False)

    # Paired tests across the 7 primary pairs + 3 baseline reference pairs
    primary_pairs = [tuple(p) for p in stat_cfg["primary_pairs"]]
    baseline_pairs = [tuple(p) for p in stat_cfg.get("baseline_pairs", [])]
    all_pairs = [(p, True) for p in primary_pairs] + [(p, False) for p in baseline_pairs]

    metric_specs = [
        ("distance_spearman", False),
        ("recall_at_30", False),
        ("jaccard_at_30", False),
        ("local_sw2", True),
        ("local_variogram_score", True),
        ("local_tail_crps", True),
        ("local_sw2_neff100", True),
        ("local_sw2_neff300", True),
        ("local_vs_neff100", True),
        ("local_tw_neff100", True),
    ]
    metric_specs = [(m, lb) for m, lb in metric_specs if m in per_seed.columns]

    paired_rows: List[Dict[str, Any]] = []
    for sc in SCENARIO_ORDER:
        sub = per_seed[per_seed["scenario"] == sc]
        prim_endpoints = set(stat_cfg["primary_endpoints"].get(sc, []))
        for metric_col, lower_better in metric_specs:
            for (m_a, m_b), is_primary_pair in all_pairs:
                dfa = sub[sub["method"] == m_a].sort_values("seed")
                dfb = sub[sub["method"] == m_b].sort_values("seed")
                if dfa.empty or dfb.empty:
                    continue
                assert list(dfa["seed"]) == list(dfb["seed"])
                va = dfa[metric_col].values
                vb = dfb[metric_col].values
                res = paired_bootstrap_inference(
                    va,
                    vb,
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
                    "is_primary_pair": is_primary_pair,
                    "is_primary_endpoint": (metric_col in prim_endpoints) and is_primary_pair,
                    "median_diff": float(np.median(va - vb)),
                    "p_value_wilcoxon": _safe_wilcoxon_p(va - vb),
                    **res,
                }
                if metric_col in per_query.columns and is_primary_pair and (metric_col in prim_endpoints):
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
    paired_df["p_value_holm_signflip"] = np.nan
    paired_df["p_value_holm_ttest"] = np.nan
    paired_df["p_value_holm_wilcoxon"] = np.nan

    # Holm-Bonferroni correction across the 7 primary method comparisons within each (scenario, primary_endpoint) family
    for sc in SCENARIO_ORDER:
        for metric_col in stat_cfg["primary_endpoints"].get(sc, []):
            mask = (
                (paired_df["scenario"] == sc)
                & (paired_df["metric"] == metric_col)
                & (paired_df["is_primary_pair"] == True)
            )
            if mask.sum() > 0:
                paired_df.loc[mask, "p_value_holm_signflip"] = holm_bonferroni_correction(
                    paired_df.loc[mask, "p_value_signflip"].values
                )
                paired_df.loc[mask, "p_value_holm_ttest"] = holm_bonferroni_correction(
                    paired_df.loc[mask, "p_value_ttest"].values
                )
                paired_df.loc[mask, "p_value_holm_wilcoxon"] = holm_bonferroni_correction(
                    paired_df.loc[mask, "p_value_wilcoxon"].values
                )

    paired_df.to_csv(stat_dir / "paired_tests.csv", index=False)
    return {"summary": summary_df, "paired_tests": paired_df}
