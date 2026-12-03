"""Aggregate all 10-seed results, run 3-level hierarchical bootstrap & paired exact sign-flip + Holm tests,
and evaluate pre-registered hypotheses H1-H4 + GO / CONDITIONAL GO / NO-GO decision (Section 10).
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
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_4_finite_sample.src.analysis.confidence_intervals import (
    holm_bonferroni_adjust,
    summarize_array_with_ci,
)
from experiments.mvp1_4_finite_sample.src.utils.reproducibility import setup_logger
from experiments.mvp1_5_single_trajectory.src.statistics import (
    evaluate_paired_comparison_across_seeds,
    evaluate_preregistered_hypotheses_and_decision,
    paired_hierarchical_bootstrap_diff,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze DCLF-MVP-1.5 10-seed results & H1-H4 statistics")
    parser.add_argument("--phase", choices=["pilot", "formal"], default="formal")
    args = parser.parse_args()

    mod_root = REPO_ROOT / "experiments" / "mvp1_5_single_trajectory"
    with open(mod_root / "config" / "mvp1_5.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = REPO_ROOT / cfg["experiment"]["output_dir"]
    per_seed_dir = out_dir / "per_seed"
    raw_dir = out_dir / "raw"
    sum_dir = out_dir / "summaries"
    sum_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("mvp1_5_analyze", out_dir / "logs" / f"analyze_{args.phase}.log")

    scenarios = list(cfg["experiment"]["scenarios"])
    target_seeds = set(int(s) for s in (cfg["experiment"]["pilot_seeds"] if args.phase == "pilot" else cfg["experiment"]["seeds"]))

    def _load_matching(pattern: str, folder: Path) -> pd.DataFrame:
        dfs = []
        for p in sorted(folder.glob(pattern)):
            df = pd.read_csv(p)
            df = df[df["seed"].isin(target_seeds)]
            if len(df) > 0:
                dfs.append(df)
        if not dfs:
            raise RuntimeError(f"No matching CSVs for {pattern} in {folder}")
        return pd.concat(dfs, ignore_index=True)

    train_df = _load_matching("*_train_summary.csv", per_seed_dir)
    bank_df = _load_matching("*_bank_summary.csv", per_seed_dir)
    ent_df = _load_matching("*_entropy_summary.csv", per_seed_dir)
    pq_df = _load_matching("*_per_query.csv", raw_dir)

    prefix = "" if args.phase == "formal" else "pilot_"
    train_df.to_csv(sum_dir / f"{prefix}all_train_summary.csv", index=False)
    bank_df.to_csv(sum_dir / f"{prefix}all_bank_summary.csv", index=False)
    ent_df.to_csv(sum_dir / f"{prefix}all_entropy_summary.csv", index=False)

    # 1. Seed-level averages (averaging over the 3 independent Test Reference Banks per seed)
    seed_df = (
        bank_df.groupby(["scenario", "seed", "ref_size", "method", "regime"], as_index=False)
        .agg(
            target_neff=("target_neff", "first"),
            selected_tau=("selected_tau", "first"),
            actual_neff_mean=("actual_neff_mean", "mean"),
            neff_max_abs_err=("neff_max_abs_err", "max"),
            local_sw2=("local_sw2", "mean"),
            local_vs_discrepancy=("local_vs_discrepancy", "mean"),
            distance_spearman=("distance_spearman", "mean"),
            recall_at_10=("recall_at_10", "mean"),
            recall_at_30=("recall_at_30", "mean"),
            recall_at_50=("recall_at_50", "mean"),
            jaccard_at_30=("jaccard_at_30", "mean"),
            obs_es=("obs_es", "mean"),
            obs_vs=("obs_vs", "mean"),
            obs_combined=("obs_combined", "mean"),
        )
    )
    seed_df.to_csv(sum_dir / f"{prefix}per_seed_summary.csv", index=False)

    # 2. Method-level summary across seeds with 95% bootstrap CIs
    st_cfg = cfg["statistics"]
    b_seed = int(st_cfg["bootstrap_seed"])
    n_hboot = int(st_cfg["hierarchical_bootstrap_resamples"])
    metrics_agg = [
        "actual_neff_mean", "local_sw2", "local_vs_discrepancy", "distance_spearman",
        "recall_at_10", "recall_at_30", "recall_at_50", "jaccard_at_30",
        "obs_es", "obs_vs", "obs_combined",
    ]
    method_rows: List[Dict[str, Any]] = []
    for (sc, ref_sz, reg, m_name), grp in seed_df.groupby(["scenario", "ref_size", "regime", "method"], sort=True):
        row: Dict[str, Any] = {
            "scenario": sc,
            "ref_size": int(ref_sz),
            "regime": reg,
            "method": m_name,
            "n_seeds": int(len(grp)),
            "neff_max_abs_err": float(grp["neff_max_abs_err"].max()),
        }
        for col in metrics_agg:
            st = summarize_array_with_ci(grp[col].values, n_resamples=3000, seed=b_seed)
            row[f"{col}_mean"] = st["mean"]
            row[f"{col}_std"] = st["std"]
            row[f"{col}_median"] = st["median"]
            row[f"{col}_ci95_low"] = st["ci95_low"]
            row[f"{col}_ci95_high"] = st["ci95_high"]
        method_rows.append(row)
    pd.DataFrame(method_rows).to_csv(sum_dir / f"{prefix}method_summary.csv", index=False)

    # 3. Entropy tercile summary across seeds
    ent_seed = (
        ent_df.groupby(["scenario", "seed", "ref_size", "regime", "entropy_group", "method"], as_index=False)
        .agg(
            entropy_mean=("entropy_mean", "mean"),
            actual_neff_mean=("actual_neff_mean", "mean"),
            local_sw2=("local_sw2", "mean"),
            local_vs_discrepancy=("local_vs_discrepancy", "mean"),
            distance_spearman=("distance_spearman", "mean"),
            recall_at_30=("recall_at_30", "mean"),
        )
    )
    ent_sum = (
        ent_seed.groupby(["scenario", "ref_size", "regime", "entropy_group", "method"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            entropy_mean=("entropy_mean", "mean"),
            actual_neff_mean=("actual_neff_mean", "mean"),
            local_sw2_mean=("local_sw2", "mean"),
            local_sw2_std=("local_sw2", "std"),
            recall_at_30_mean=("recall_at_30", "mean"),
            distance_spearman_mean=("distance_spearman", "mean"),
        )
    )
    ent_sum.to_csv(sum_dir / f"{prefix}entropy_summary.csv", index=False)

    # 4. Core Paired Comparisons (Seed-level Exact Sign-Flip + Holm + 3-Level Hierarchical Bootstrap)
    core_comps = [tuple(p) for p in st_cfg["core_comparisons"]]
    regimes_test = ["matched_neff_100", "matched_neff_300", "natural_softmax"]
    metrics_test = [
        ("local_sw2", True),
        ("local_vs_discrepancy", True),
        ("distance_spearman", False),
        ("recall_at_30", False),
        ("obs_es", True),
        ("obs_vs", True),
    ]

    seeds_sorted = sorted(target_seeds)
    banks_sorted = sorted(pq_df["bank_id"].unique().tolist())

    paired_rows: List[Dict[str, Any]] = []
    sd600 = seed_df[seed_df["ref_size"] == 600]
    for sc in scenarios:
        pq_sc = pq_df[pq_df["scenario"] == sc]
        for reg in regimes_test:
            sd_sr = sd600[(sd600["scenario"] == sc) & (sd600["regime"] == reg)]
            pq_sr = pq_sc[pq_sc["regime"] == reg]
            for ma, mb in core_comps:
                ga = sd_sr[sd_sr["method"] == ma].sort_values("seed")
                gb = sd_sr[sd_sr["method"] == mb].sort_values("seed")
                if len(ga) != len(seeds_sorted) or len(gb) != len(seeds_sorted):
                    continue
                assert np.array_equal(ga["seed"].values, gb["seed"].values)

                # Build 3D arrays (S, B, Q) for exact 3-level paired hierarchical bootstrap
                pqa = pq_sr[pq_sr["method"] == ma].sort_values(["seed", "bank_id", "query_idx"])
                pqb = pq_sr[pq_sr["method"] == mb].sort_values(["seed", "bank_id", "query_idx"])
                n_s = len(seeds_sorted)
                n_b = len(banks_sorted)
                n_q = len(pqa) // max(n_s * n_b, 1)

                for met, lower_better in metrics_test:
                    res_seed = evaluate_paired_comparison_across_seeds(
                        ga[met].values, gb[met].values, lower_is_better=lower_better, seed=b_seed
                    )
                    if met in pqa.columns and len(pqa) == n_s * n_b * n_q and n_q > 0:
                        arr_a = pqa[met].values.reshape(n_s, n_b, n_q)
                        arr_b = pqb[met].values.reshape(n_s, n_b, n_q)
                        hb = paired_hierarchical_bootstrap_diff(
                            arr_a, arr_b, n_resamples=n_hboot, ci_level=0.95, seed=b_seed
                        )
                    else:
                        hb = {
                            "hier_abs_ci95_low": res_seed["seed_ci95_low"],
                            "hier_abs_ci95_high": res_seed["seed_ci95_high"],
                            "hier_rel_ci95_low": float("nan"),
                            "hier_rel_ci95_high": float("nan"),
                        }
                    paired_rows.append(
                        {
                            "scenario": sc,
                            "ref_size": 600,
                            "regime": reg,
                            "method_a": ma,
                            "method_b": mb,
                            "metric": met,
                            "lower_is_better": lower_better,
                            **res_seed,
                            "hier_abs_ci95_low": hb["hier_abs_ci95_low"],
                            "hier_abs_ci95_high": hb["hier_abs_ci95_high"],
                            "hier_rel_ci95_low": hb["hier_rel_ci95_low"],
                            "hier_rel_ci95_high": hb["hier_rel_ci95_high"],
                        }
                    )

    paired_df = pd.DataFrame(paired_rows)
    # Holm-Bonferroni adjustment within each (regime, metric, comparison pair) across 4 scenarios
    paired_df["p_holm"] = np.nan
    for (reg, met, ma, mb), grp in paired_df.groupby(["regime", "metric", "method_a", "method_b"]):
        paired_df.loc[grp.index, "p_holm"] = holm_bonferroni_adjust(grp["p_exact_sign_flip"].values)
    paired_df["significant_holm_005"] = paired_df["p_holm"] < 0.05
    paired_df.to_csv(sum_dir / f"{prefix}paired_statistical_tests.csv", index=False)

    # 5. Pre-registered H1-H4 Evaluation & GO / CONDITIONAL GO / NO-GO Verdict
    verdict = evaluate_preregistered_hypotheses_and_decision(
        paired_df=paired_df,
        bank_df=bank_df,
        non_inferiority_margin=float(st_cfg["non_inferiority_rel_margin"]),
        min_seed_wins_h1=int(st_cfg["min_seed_wins_h1"]) if args.phase == "formal" else 2,
    )
    verdict["phase"] = args.phase
    verdict["n_seeds"] = len(seeds_sorted)
    verdict["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    verdict["n_failed_training_runs"] = int(train_df["failed_flag"].sum())
    verdict["total_training_runs"] = int(len(train_df))
    with open(sum_dir / f"{prefix}hypothesis_verdict.json", "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2, ensure_ascii=False)

    logger.info("=" * 72)
    logger.info("[%s VERDICT] %s | H1=%s (wins=%d/%d, diff=%.4f, p_holm=%.4f) | H2=%s | H3=%s | H4=%s",
                args.phase.upper(), verdict["decision"],
                verdict["H1"]["passed"], verdict["H1"]["wins_over_10"], len(seeds_sorted),
                verdict["H1"]["sw2_diff"], verdict["H1"]["sw2_p_holm"],
                verdict["H2"]["passed"], verdict["H3"]["passed"], verdict["H4"]["passed"])
    logger.info("=" * 72)


if __name__ == "__main__":
    main()
