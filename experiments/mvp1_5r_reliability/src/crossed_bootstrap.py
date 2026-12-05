"""Task 3: Crossed-Cluster Paired Bootstrap for DCLF-MVP-1.5R (Section 5).

Fixes the MVP-1.5 nested bootstrap bug where queries were resampled independently per Reference Bank
even though all 3 Reference Banks share the exact same Test Queries within each Seed.

Key guarantees:
  - Within each resampled seed s, draws `sampled_queries` ONCE (shared across all sampled banks)
    and `sampled_banks` ONCE (shared across all sampled queries), taking the exact crossed product
    `diff[s, sampled_banks[:, None], sampled_queries[None, :]]`.
  - Both compared methods A and B use IDENTICAL resampling indices for exact pairing.
  - Supports explicit alignment by real `query_idx` IDs via `align_sbq_by_query_ids()` so array
    positions are never blindly trusted if any bank has different ordering or missing IDs.
  - Provides side-by-side comparison with MVP-1.5's legacy nested bootstrap.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from experiments.mvp1_5_single_trajectory.src.statistics import (
    evaluate_paired_comparison_across_seeds,
    paired_hierarchical_bootstrap_diff,
)


def align_sbq_by_query_ids(
    df: pd.DataFrame,
    method_a: str,
    method_b: str,
    metric_col: str,
    seeds: Optional[Sequence[int]] = None,
    banks: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build strictly aligned (S, B, Q) arrays for method_a and method_b using real (seed, bank_id, query_idx) IDs.

    Verifies that for every seed, the exact intersection of query_idx across all banks and both methods
    is aligned by true query_idx rather than raw row order.
    """
    use_seeds = sorted(int(x) for x in (seeds if seeds is not None else df["seed"].unique()))
    use_banks = sorted(int(x) for x in (banks if banks is not None else df["bank_id"].unique()))

    sub_a = df[df["method"] == method_a]
    sub_b = df[df["method"] == method_b]

    # Determine common query_idx per seed (intersection across all banks and both methods)
    per_seed_a: List[np.ndarray] = []
    per_seed_b: List[np.ndarray] = []
    q_counts: List[int] = []

    for s in use_seeds:
        sa = sub_a[sub_a["seed"] == s]
        sb = sub_b[sub_b["seed"] == s]
        common_q: Optional[set] = None
        for b in use_banks:
            qa = set(sa[sa["bank_id"] == b]["query_idx"].astype(int).tolist())
            qb = set(sb[sb["bank_id"] == b]["query_idx"].astype(int).tolist())
            cur = qa.intersection(qb)
            common_q = cur if common_q is None else common_q.intersection(cur)
        q_sorted = sorted(common_q) if common_q else []
        if len(q_sorted) == 0:
            raise ValueError(f"Zero common query_idx for seed={s}, {method_a} vs {method_b}")
        q_counts.append(len(q_sorted))

        mat_a = np.empty((len(use_banks), len(q_sorted)), dtype=np.float64)
        mat_b = np.empty((len(use_banks), len(q_sorted)), dtype=np.float64)
        for bi, b in enumerate(use_banks):
            pa = sa[sa["bank_id"] == b].set_index("query_idx")[metric_col].loc[q_sorted].to_numpy(dtype=np.float64)
            pb = sb[sb["bank_id"] == b].set_index("query_idx")[metric_col].loc[q_sorted].to_numpy(dtype=np.float64)
            mat_a[bi] = pa
            mat_b[bi] = pb
        per_seed_a.append(mat_a)
        per_seed_b.append(mat_b)

    if len(set(q_counts)) != 1:
        # Trim to global minimum common count while preserving real sorted query_idx per seed
        min_q = min(q_counts)
        per_seed_a = [m[:, :min_q] for m in per_seed_a]
        per_seed_b = [m[:, :min_q] for m in per_seed_b]

    arr_a = np.stack(per_seed_a, axis=0)  # (S, B, Q)
    arr_b = np.stack(per_seed_b, axis=0)  # (S, B, Q)
    meta = {
        "n_seeds": int(arr_a.shape[0]),
        "n_banks": int(arr_a.shape[1]),
        "n_queries": int(arr_a.shape[2]),
        "seeds": use_seeds,
        "banks": use_banks,
        "aligned_by_query_idx": True,
    }
    return arr_a, arr_b, meta


def paired_crossed_cluster_bootstrap_diff(
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_boot: int = 2000,
    ci_level: float = 0.95,
    seed: int = 20261591,
    query_ids_by_seed_bank: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Paired Crossed-Cluster Bootstrap preserving Query x Reference Bank cross-dependence (Section 5.2).

    Args:
        values_a: (S, B, Q) float64 metric values for method A.
        values_b: (S, B, Q) float64 metric values for method B.
        n_boot: Number of bootstrap replicates.
        ci_level: Confidence level (default 0.95).
        seed: Random seed.
        query_ids_by_seed_bank: Optional (S, B, Q) integer array of true query IDs. If provided and
            ordering differs across banks within a seed, values are first aligned by true query ID
            across all banks before crossed resampling.

    Returns:
        Dictionary with point estimates and crossed-cluster bootstrap absolute & relative 95% CIs.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"Expected equal 3D shapes (S, B, Q), got {a.shape} vs {b.shape}")

    s_dim, b_dim, q_dim = a.shape

    # Optional explicit alignment by true query IDs across banks within each seed (Section 5.2)
    if query_ids_by_seed_bank is not None:
        qids = np.asarray(query_ids_by_seed_bank)
        if qids.shape != a.shape:
            raise ValueError(f"query_ids_by_seed_bank shape {qids.shape} != {a.shape}")
        a_aligned = np.empty_like(a)
        b_aligned = np.empty_like(b)
        for s in range(s_dim):
            ref_ids = np.sort(qids[s, 0])
            for bk in range(b_dim):
                order = np.argsort(qids[s, bk])
                if not np.array_equal(qids[s, bk, order], ref_ids):
                    raise ValueError(
                        f"Query IDs in seed {s}, bank {bk} do not match bank 0; intersect/align before calling."
                    )
                a_aligned[s, bk] = a[s, bk, order]
                b_aligned[s, bk] = b[s, bk, order]
        a = a_aligned
        b = b_aligned

    diff = a - b  # (S, B, Q)
    rng = np.random.default_rng(int(seed))

    boot_abs = np.empty(int(n_boot), dtype=np.float64)
    boot_rel = np.empty(int(n_boot), dtype=np.float64)

    for r in range(int(n_boot)):
        sampled_seeds = rng.integers(0, s_dim, size=s_dim)
        sum_diff = 0.0
        sum_b = 0.0
        count_valid = 0

        for s in sampled_seeds:
            # Shared query indices across ALL sampled banks; shared bank indices across ALL sampled queries!
            sampled_queries = rng.integers(0, q_dim, size=q_dim)
            sampled_banks = rng.integers(0, b_dim, size=b_dim)

            d_sample = diff[s, sampled_banks[:, None], sampled_queries[None, :]]
            b_sample = b[s, sampled_banks[:, None], sampled_queries[None, :]]

            valid = np.isfinite(d_sample) & np.isfinite(b_sample)
            if np.any(valid):
                sum_diff += float(np.sum(d_sample[valid]))
                sum_b += float(np.sum(b_sample[valid]))
                count_valid += int(np.sum(valid))

        if count_valid > 0:
            mean_d_r = sum_diff / float(count_valid)
            mean_b_r = sum_b / float(count_valid)
            boot_abs[r] = mean_d_r
            boot_rel[r] = mean_d_r / max(abs(mean_b_r), 1e-12)
        else:
            boot_abs[r] = float("nan")
            boot_rel[r] = float("nan")

    alpha = 1.0 - float(ci_level)
    abs_lo, abs_hi = np.nanquantile(boot_abs, [0.5 * alpha, 1.0 - 0.5 * alpha])
    rel_lo, rel_hi = np.nanquantile(boot_rel, [0.5 * alpha, 1.0 - 0.5 * alpha])
    mean_a = float(np.nanmean(a))
    mean_b = float(np.nanmean(b))
    mean_d = mean_a - mean_b
    rel_d = mean_d / max(abs(mean_b), 1e-12)

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_d,
        "rel_diff": rel_d,
        "crossed_abs_ci95_low": float(abs_lo),
        "crossed_abs_ci95_high": float(abs_hi),
        "crossed_rel_ci95_low": float(rel_lo),
        "crossed_rel_ci95_high": float(rel_hi),
        "crossed_boot_se_abs": float(np.nanstd(boot_abs, ddof=1)),
        "crossed_boot_se_rel": float(np.nanstd(boot_rel, ddof=1)),
    }


def compare_crossed_vs_legacy_bootstrap(
    values_a: np.ndarray,
    values_b: np.ndarray,
    lower_is_better: bool = True,
    n_boot: int = 2000,
    ci_level: float = 0.95,
    seed: int = 20261591,
) -> Dict[str, Any]:
    """Compute Seed-level exact sign-flip + Crossed Bootstrap + Legacy Nested Bootstrap side-by-side (Section 5.3)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    seed_means_a = np.nanmean(a, axis=(1, 2))
    seed_means_b = np.nanmean(b, axis=(1, 2))

    seed_stats = evaluate_paired_comparison_across_seeds(
        seed_means_a=seed_means_a,
        seed_means_b=seed_means_b,
        lower_is_better=lower_is_better,
        n_boot=max(2000, int(n_boot)),
        seed=int(seed),
    )
    crossed = paired_crossed_cluster_bootstrap_diff(
        values_a=a,
        values_b=b,
        n_boot=int(n_boot),
        ci_level=ci_level,
        seed=int(seed),
    )
    legacy = paired_hierarchical_bootstrap_diff(
        vals_a_sbq=a,
        vals_b_sbq=b,
        n_resamples=int(n_boot),
        ci_level=ci_level,
        seed=int(seed),
    )

    crossed_width = crossed["crossed_abs_ci95_high"] - crossed["crossed_abs_ci95_low"]
    legacy_width = legacy["hier_abs_ci95_high"] - legacy["hier_abs_ci95_low"]
    width_ratio = crossed_width / max(legacy_width, 1e-12)

    return {
        **seed_stats,
        "crossed_abs_ci95_low": crossed["crossed_abs_ci95_low"],
        "crossed_abs_ci95_high": crossed["crossed_abs_ci95_high"],
        "crossed_rel_ci95_low": crossed["crossed_rel_ci95_low"],
        "crossed_rel_ci95_high": crossed["crossed_rel_ci95_high"],
        "crossed_rel_ci95_low_pct": 100.0 * crossed["crossed_rel_ci95_low"],
        "crossed_rel_ci95_high_pct": 100.0 * crossed["crossed_rel_ci95_high"],
        "crossed_boot_se_abs": crossed["crossed_boot_se_abs"],
        "legacy_abs_ci95_low": legacy["hier_abs_ci95_low"],
        "legacy_abs_ci95_high": legacy["hier_abs_ci95_high"],
        "legacy_rel_ci95_low": legacy["hier_rel_ci95_low"],
        "legacy_rel_ci95_high": legacy["hier_rel_ci95_high"],
        "legacy_rel_ci95_low_pct": 100.0 * legacy["hier_rel_ci95_low"],
        "legacy_rel_ci95_high_pct": 100.0 * legacy["hier_rel_ci95_high"],
        "ci_width_ratio_crossed_over_legacy": float(width_ratio),
    }
