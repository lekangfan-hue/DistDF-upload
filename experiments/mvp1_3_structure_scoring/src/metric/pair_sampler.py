"""Unified deterministic stratified pair & triplet sampler shared across M2-M7.

Anti-leakage guarantee:
    Training pairs/triplets are constructed strictly from training split indices [0, N_train).
    Validation pairs/triplets are constructed strictly from validation split indices [0, N_val).
    Test indices NEVER enter this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class SharedPairTripletSet:
    """Fixed pair and triplet index sets shared identically across all compared metric methods."""

    pair_i: np.ndarray          # (N_pairs,) int64
    pair_j: np.ndarray          # (N_pairs,) int64
    trip_a: np.ndarray          # (N_triplets,) int64 anchor
    trip_b: np.ndarray          # (N_triplets,) int64 candidate 1
    trip_c: np.ndarray          # (N_triplets,) int64 candidate 2
    n_samples: int
    positive_fraction_actual: float


def build_shared_pair_triplet_set(
    reference_div_matrix: np.ndarray,
    n_pairs: int,
    n_triplets: int,
    positive_fraction: float = 0.5,
    seed: int = 20261300,
) -> SharedPairTripletSet:
    """Build stratified (low vs high divergence) pairs and triplets shared by all methods.

    Stratification uses the median of strictly upper-triangular entries of reference_div_matrix
    (e.g., training-split SW2 or ES divergence) so positive_fraction of pairs lie in the lower
    half of divergence values and (1 - positive_fraction) lie in the upper half.
    """
    d = np.asarray(reference_div_matrix, dtype=np.float64)
    n = d.shape[0]
    if d.shape != (n, n):
        raise ValueError(f"Expected square matrix, got {d.shape}")

    rng = np.random.default_rng(int(seed))
    tri_i, tri_j = np.triu_indices(n, k=1)
    tri_vals = d[tri_i, tri_j]
    med = float(np.median(tri_vals))

    low_idx = np.where(tri_vals <= med)[0]
    high_idx = np.where(tri_vals > med)[0]
    if len(high_idx) == 0:
        high_idx = np.arange(len(tri_vals))
    if len(low_idx) == 0:
        low_idx = np.arange(len(tri_vals))

    n_pos = int(round(int(n_pairs) * float(positive_fraction)))
    n_neg = int(n_pairs) - n_pos

    sel_low = rng.choice(low_idx, size=n_pos, replace=(n_pos > len(low_idx)))
    sel_high = rng.choice(high_idx, size=n_neg, replace=(n_neg > len(high_idx)))
    sel_all = np.concatenate([sel_low, sel_high])
    rng.shuffle(sel_all)

    # Randomly orient (i, j) vs (j, i) for symmetry
    p_i = tri_i[sel_all].copy()
    p_j = tri_j[sel_all].copy()
    swap = rng.random(len(sel_all)) < 0.5
    p_i[swap], p_j[swap] = p_j[swap], p_i[swap]

    # Sample triplets (a, b, c) with distinct indices
    t_a = rng.integers(0, n, size=int(n_triplets))
    t_b = (t_a + rng.integers(1, n, size=int(n_triplets))) % n
    t_c = (t_a + rng.integers(1, n, size=int(n_triplets))) % n
    same_bc = t_b == t_c
    t_c[same_bc] = (t_c[same_bc] + 1) % n
    same_ac = t_a == t_c
    t_c[same_ac] = (t_c[same_ac] + 1) % n

    actual_pos = float(np.mean(d[p_i, p_j] <= med))
    return SharedPairTripletSet(
        pair_i=p_i.astype(np.int64),
        pair_j=p_j.astype(np.int64),
        trip_a=t_a.astype(np.int64),
        trip_b=t_b.astype(np.int64),
        trip_c=t_c.astype(np.int64),
        n_samples=n,
        positive_fraction_actual=actual_pos,
    )


def orient_triplets_for_target(
    trip_a: np.ndarray,
    trip_b: np.ndarray,
    trip_c: np.ndarray,
    target_div_matrix: np.ndarray,
    tie_eps: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orient shared (a, b, c) into (anchor, pos, neg) such that D_target(a, pos) < D_target(a, neg)."""
    d_ab = target_div_matrix[trip_a, trip_b]
    d_ac = target_div_matrix[trip_a, trip_c]
    valid = np.abs(d_ab - d_ac) > tie_eps
    a = trip_a[valid]
    b = trip_b[valid]
    c = trip_c[valid]
    ab_less = d_ab[valid] < d_ac[valid]
    pos = np.where(ab_less, b, c)
    neg = np.where(ab_less, c, b)
    return a.astype(np.int64), pos.astype(np.int64), neg.astype(np.int64)
