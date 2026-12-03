"""Confidence intervals, exact paired permutation tests, Holm-Bonferroni, and 3-level hierarchical bootstrap."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def holm_bonferroni_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Standard Holm-Bonferroni step-down family-wise error rate adjustment."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def paired_permutation_test(
    x: Sequence[float],
    y: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 20261401,
) -> float:
    """Two-sided paired sign-flip permutation test on diffs d = x - y.

    Uses exact enumeration over all 2^n sign configurations when n <= 14 (e.g. n=10 -> 1024 exact),
    and Monte Carlo sign-flips otherwise.
    """
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0 or np.all(np.abs(d) < 1e-15):
        return 1.0
    obs = abs(float(np.mean(d)))
    if n <= 14:
        # Exact enumeration of all 2^n sign flips
        idx = np.arange(1 << n, dtype=np.uint32)[:, None]
        bits = ((idx >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
        signs = 2.0 * bits - 1.0
        perm_means = np.abs(signs @ d) / float(n)
        return float(np.mean(perm_means >= obs - 1e-15))
    rng = np.random.default_rng(int(seed))
    signs = rng.choice([-1.0, 1.0], size=(int(n_resamples), n))
    perm_means = np.abs(signs @ d) / float(n)
    return float((np.sum(perm_means >= obs - 1e-15) + 1) / (int(n_resamples) + 1))


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 5000,
    ci_level: float = 0.95,
    seed: int = 20261401,
    stat: str = "mean",
) -> Tuple[float, float]:
    """Nonparametric percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"))
    if n == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    samples = arr[idx]
    if stat == "median":
        stats = np.median(samples, axis=1)
    else:
        stats = np.mean(samples, axis=1)
    alpha = 1.0 - float(ci_level)
    lo, hi = np.quantile(stats, [0.5 * alpha, 1.0 - 0.5 * alpha])
    return (float(lo), float(hi))


def summarize_array_with_ci(
    values: Sequence[float],
    n_resamples: int = 5000,
    ci_level: float = 0.95,
    seed: int = 20261401,
) -> Dict[str, float]:
    """Return mean, std, median, and 95% bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    lo, hi = bootstrap_ci(arr, n_resamples=n_resamples, ci_level=ci_level, seed=seed, stat="mean")
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "ci95_low": lo,
        "ci95_high": hi,
    }


def hierarchical_bootstrap_ci(
    tensor_spr: np.ndarray,
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 20261401,
) -> Dict[str, float]:
    """Three-level hierarchical bootstrap (Section 11):
    Level 1: resample random seeds S (with replacement)
    Level 2: within each sampled seed, resample context pairs P (with replacement)
    Level 3: within each sampled pair, resample Monte Carlo replicates R (with replacement)

    Args:
        tensor_spr: shape (S, P, R) float64 metric values (or error/difference values).
    """
    arr = np.asarray(tensor_spr, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (S, P, R), got {arr.shape}")
    s_dim, p_dim, r_dim = arr.shape
    rng = np.random.default_rng(int(seed))

    # Efficient exact 3-level resampling:
    # For each bootstrap draw b: pick S seeds; for each picked seed, pick P pairs with replacement;
    # for each picked pair, draw R replicates with replacement (or use multinomial weights for O(1) memory).
    boot_means = np.empty(int(n_resamples), dtype=np.float64)
    # Precompute pair means and pair variances or sample directly in chunks
    # Direct sampling of (S, P) pair indices + random R replicate index per pair mean:
    # Actually resampling R replicates per (s, p) is equivalent to drawing Multinomial(R, 1/R)/R weights!
    for b in range(int(n_resamples)):
        s_idx = rng.integers(0, s_dim, size=s_dim)
        p_idx = rng.integers(0, p_dim, size=(s_dim, p_dim))
        # Level 3: resample R indices for every selected (seed, pair)
        r_idx = rng.integers(0, r_dim, size=(s_dim, p_dim, r_dim))
        vals = arr[s_idx[:, None, None], p_idx[:, :, None], r_idx]
        boot_means[b] = float(np.nanmean(vals))

    alpha = 1.0 - float(ci_level)
    lo, hi = np.quantile(boot_means, [0.5 * alpha, 1.0 - 0.5 * alpha])
    return {
        "mean": float(np.nanmean(arr)),
        "hier_boot_mean": float(np.mean(boot_means)),
        "hier_boot_std": float(np.std(boot_means, ddof=1)),
        "hier_ci95_low": float(lo),
        "hier_ci95_high": float(hi),
    }
