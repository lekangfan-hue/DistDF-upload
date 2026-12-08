"""Seed-level paired randomization and seed/context hierarchical confidence intervals."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import t

from experiments.mvp1_4_finite_sample.src.analysis.confidence_intervals import holm_bonferroni_adjust

SCORE_COLUMNS = (
    "local_sw2", "local_variogram", "tail_error", "predictive_es", "predictive_vs", "marginal_crps",
    "coverage_50", "coverage_80", "coverage_90", "local_variogram_cross_aux", "predictive_vs_cross_aux",
    "spearman", "kendall", "pairwise_accuracy", "recall_10", "recall_30", "recall_50",
    "ess_observed", "weight_es", "weight_vs", "max_reference_weight",
)
METRIC_GROUP = ("split", "regime", "setting", "reference_size", "target_ess", "method")


def summary(frame: pd.DataFrame, confidence: float) -> pd.DataFrame:
    pooled = frame.assign(regime="ALL")
    source = pd.concat([frame, pooled], ignore_index=True)
    records = []
    for key, group in source.groupby(list(METRIC_GROUP), sort=True):
        seeds = group.groupby("seed")[list(SCORE_COLUMNS)].mean()
        for metric, values in seeds.items():
            values = values.dropna()
            if values.empty:
                continue
            n = len(values)
            average = float(values.mean())
            stddev = float(values.std()) if n > 1 else float("nan")
            margin = t.ppf(0.5 + confidence / 2, n - 1) * stddev / np.sqrt(n)
            records.append({
                **dict(zip(METRIC_GROUP, key, strict=True)), "metric": metric,
                "mean": average, "std": stddev, "ci_low": average - margin, "ci_high": average + margin,
                "n_seeds": n, "n_queries": int(group[metric].notna().sum()),
            })
    return pd.DataFrame(records)


def _cluster_bootstrap(groups: list[np.ndarray], count: int, confidence: float, seed: int):
    rng = np.random.default_rng(seed)
    n_seeds = len(groups)
    draws = rng.integers(n_seeds, size=(count, n_seeds))
    per_draw = np.empty_like(draws, dtype=np.float64)
    for i, observations in enumerate(groups):
        row, col = np.nonzero(draws == i)
        for start in range(0, len(row), 256):
            section = slice(start, start + 256)
            sample = rng.integers(len(observations), size=(len(row[section]), len(observations)))
            per_draw[row[section], col[section]] = observations[sample].mean(axis=1)
    return np.quantile(per_draw.mean(axis=1), [(1 - confidence) / 2, (1 + confidence) / 2])


def paired(left, right, metric, resamples, confidence, bootstrap_seed):
    keys = ["seed", "id", "split"]
    left = left[keys + [metric]].set_index(keys).sort_index()
    right = right[keys + [metric]].set_index(keys).sort_index()
    if not left.index.is_unique or not right.index.is_unique or not left.index.equals(right.index):
        raise ValueError("Paired comparisons require the same seed, split and sample IDs")
    difference = (left[metric] - right[metric]).dropna()
    groups = [values.to_numpy() for _, values in difference.groupby(level="seed")]
    if not groups:
        raise ValueError("No finite paired observations")
    averages = np.asarray([observations.mean() for observations in groups])
    mean = float(averages.mean())
    signs = np.asarray(list(itertools.product((-1, 1), repeat=len(averages))))
    randomized = signs @ averages / len(averages)
    p = float(np.mean(np.abs(randomized) >= abs(mean) - 1e-12))
    low, high = _cluster_bootstrap(groups, resamples, confidence, bootstrap_seed)
    reference_mean = float(right.groupby(level="seed")[metric].mean().mean())
    sample_sd = averages.std(ddof=1) if len(averages) > 1 else float("nan")
    return {
        "difference": mean, "ci_low": low, "ci_high": high, "permutation_p": p,
        "paired_cohen_dz": mean / sample_sd if sample_sd > 0 else np.nan,
        "percent_change": 100 * mean / reference_mean if reference_mean != 0 else np.nan,
        "seed_wins": int(np.sum(averages < 0)), "n_seeds": len(averages), "n_contexts": len(difference),
    }


def run_comparisons(frame: pd.DataFrame, config: dict, full: bool) -> pd.DataFrame:
    main = frame[(frame["setting"] == "primary") & (frame["target_ess"] == config["primary_ess"])]
    work = [
        ("primary_sw2", "mixed_test", "ALL", "M5", method, "local_sw2")
        for method in ("M0", "M1", "M2", "M3", "M4")
    ]
    work.extend(("H1_single", "single_test", "ALL", "M2", method, "local_sw2") for method in ("M0", "M1"))
    work.extend(("H2_combination", "mixed_test", "ALL", "M4", method, metric)
                for method in ("M2", "M3") for metric in ("local_sw2", "predictive_es", "predictive_vs"))
    work.extend(("H3_controls", "mixed_test", "ALL", "M5", method, metric)
                for method in ("M4", "M5_shuffled", "M5_global")
                for metric in ("local_sw2", "predictive_es", "predictive_vs"))
    work.extend(("OOD_extrapolation", "extrapolation_test", "ALL", "M5", method, metric)
                for method in ("M0", "M1", "M4") for metric in ("local_sw2", "local_variogram", "tail_error"))
    work.extend(("OOD_regime", "mixed_test", regime, "M5", "M4", "local_sw2") for regime in ("ABC", "BCD", "ABCD"))
    work.extend(("single_regime", "single_test", regime, "M4", method, metric)
                for regime, method, metric in [
                    ("A", "M2", "local_sw2"), ("C", "M2", "local_variogram"), ("D", "M2", "tail_error"),
                ])
    work.extend(("secondary_predictive", "mixed_test", "ALL", "M5", method, metric)
                for method in ("M0", "M1", "M2", "M3", "M4")
                for metric in ("local_variogram", "tail_error", "predictive_es", "predictive_vs", "marginal_crps"))
    records = []
    for family, split, regime, method, comparator, metric in work:
        sample = main[main["split"] == split]
        if regime != "ALL":
            sample = sample[sample["regime"] == regime]
        left, right = sample[sample["method"] == method], sample[sample["method"] == comparator]
        estimates = paired(left, right, metric, config["bootstrap_resamples"], config["confidence_level"],
                           config["bootstrap_seed"])
        records.append(dict(family=family, split=split, regime=regime, method=method,
                            comparator=comparator, metric=metric, **estimates))
    sizes = config["reference_sizes" if full else "pilot_reference_sizes"]
    sample = frame[(frame["split"] == "mixed_test") & (frame["setting"] == "reference_scaling")]
    for method, group in sample.groupby("method"):
        estimates = paired(
            group[group["reference_size"] == max(sizes)], group[group["reference_size"] == min(sizes)],
            "local_sw2", config["bootstrap_resamples"], config["confidence_level"], config["bootstrap_seed"],
        )
        records.append(dict(family="reference_scaling", split="mixed_test", regime="ALL",
                            method=method, comparator=f"{max(sizes)} vs {min(sizes)}", metric="local_sw2", **estimates))
    comparisons = pd.DataFrame(records)
    comparisons["holm_p"] = np.nan
    for _, family in comparisons.groupby("family"):
        comparisons.loc[family.index, "holm_p"] = holm_bonferroni_adjust(family["permutation_p"])
    return comparisons
