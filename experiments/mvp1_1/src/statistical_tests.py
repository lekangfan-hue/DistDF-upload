"""Statistical inference: paired Bootstrap, exact sign-flip permutation, Holm correction, and hierarchical Bootstrap."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def mean_std_t_ci(values: np.ndarray, ci_level: float = 0.95) -> Tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return mean, 0.0, mean, mean
    sd = float(np.std(arr, ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.5 + ci_level / 2.0, df=n - 1))
    return mean, sd, mean - t_crit * se, mean + t_crit * se


def paired_bootstrap_inference(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    lower_is_better: bool = True,
    n_resamples: int = 10000,
    seed: int = 20261202,
    ci_level: float = 0.95,
) -> Dict[str, float]:
    """Paired seed-level statistical comparison for diff = A - B."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    n = len(diff)
    obs_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    rel_pct = float(100.0 * obs_diff / max(abs(float(np.mean(b))), 1e-12))

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = np.mean(diff[idx], axis=1)
    alpha = 1.0 - ci_level
    ci_lo = float(np.quantile(boot_means, alpha / 2.0))
    ci_hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    # Exact two-sided sign-flip permutation p-value for n <= 12
    if n <= 12:
        signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * n)).T.reshape(-1, n)
        perm_means = np.mean(signs * diff[None, :], axis=1)
        p_perm = float(np.mean(np.abs(perm_means) >= abs(obs_diff) - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(int(n_resamples), n))
        perm_means = np.mean(signs * diff[None, :], axis=1)
        p_perm = float((np.sum(np.abs(perm_means) >= abs(obs_diff) - 1e-12) + 1) / (n_resamples + 1))

    if n > 1 and sd_diff > 1e-12:
        t_stat, p_ttest = stats.ttest_rel(a, b)
        cohen_d = obs_diff / sd_diff
    else:
        t_stat, p_ttest, cohen_d = 0.0, 1.0, 0.0

    a_wins = int(np.sum(a < b)) if lower_is_better else int(np.sum(a > b))
    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff_a_minus_b": obs_diff,
        "sd_diff": sd_diff,
        "rel_change_pct": rel_pct,
        "boot_ci95_low": ci_lo,
        "boot_ci95_high": ci_hi,
        "p_value_signflip": p_perm,
        "p_value_ttest": float(p_ttest),
        "t_stat": float(t_stat),
        "cohen_d_paired": float(cohen_d),
        "a_wins_out_of_n": a_wins,
        "n_seeds": n,
    }


def holm_bonferroni_correction(p_values: Sequence[float]) -> np.ndarray:
    """Apply Holm-Bonferroni step-down multiple testing adjustment."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    p_sorted = p[order]
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i in range(m):
        val = (m - i) * p_sorted[i]
        running_max = max(running_max, val)
        adj_sorted[i] = min(running_max, 1.0)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def hierarchical_bootstrap_diff_ci(
    per_query_df: pd.DataFrame,
    scenario: str,
    method_a: str,
    method_b: str,
    metric_col: str,
    n_resamples: int = 2000,
    seed: int = 20261202,
    ci_level: float = 0.95,
) -> Tuple[float, float, float]:
    """Two-level hierarchical Bootstrap (resample seeds, then queries within each resampled seed)."""
    sub = per_query_df[per_query_df["scenario"] == scenario]
    df_a = sub[sub["method"] == method_a][["seed", "query_idx", metric_col]].rename(columns={metric_col: "a"})
    df_b = sub[sub["method"] == method_b][["seed", "query_idx", metric_col]].rename(columns={metric_col: "b"})
    merged = df_a.merge(df_b, on=["seed", "query_idx"], how="inner")
    merged["diff"] = merged["a"] - merged["b"]

    seeds = sorted(merged["seed"].unique())
    n_seeds = len(seeds)
    # Build matrix (n_seeds, n_queries_per_seed)
    mats = [merged[merged["seed"] == s].sort_values("query_idx")["diff"].values for s in seeds]
    diff_mat = np.stack(mats, axis=0)  # (S, Q)
    n_q = diff_mat.shape[1]

    rng = np.random.default_rng(int(seed))
    boot_vals = np.empty(int(n_resamples), dtype=np.float64)
    for r in range(int(n_resamples)):
        s_idx = rng.integers(0, n_seeds, size=n_seeds)
        q_idx = rng.integers(0, n_q, size=(n_seeds, n_q))
        sampled = diff_mat[s_idx[:, None], q_idx]
        boot_vals[r] = float(np.mean(sampled))

    alpha = 1.0 - ci_level
    return (
        float(np.mean(diff_mat)),
        float(np.quantile(boot_vals, alpha / 2.0)),
        float(np.quantile(boot_vals, 1.0 - alpha / 2.0)),
    )
