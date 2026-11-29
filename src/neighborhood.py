"""KNN neighborhood construction, softmax weighting, effective sample size, and validation tau selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from src.evaluation_metrics import compute_energy_score_batch


@dataclass
class NeighborhoodResult:
    """Local weighted neighborhood around each query sample."""

    indices: np.ndarray     # shape (N_query, K), int64
    distances: np.ndarray   # shape (N_query, K), float64
    weights: np.ndarray     # shape (N_query, K), float64, rows sum to 1
    n_eff: np.ndarray       # shape (N_query,), float64


def assert_disjoint_episode_ids(
    query_episode_ids: Optional[Sequence[str]],
    ref_episode_ids: Optional[Sequence[str]],
) -> None:
    """Ensure no query episode appears in the reference library."""
    if query_episode_ids is None or ref_episode_ids is None:
        return
    overlap = set(query_episode_ids).intersection(ref_episode_ids)
    if overlap:
        raise ValueError(
            f"Data leakage detected: {len(overlap)} query episode(s) appear in reference set "
            f"(examples: {list(overlap)[:3]})."
        )


def compute_softmax_weights(distances: np.ndarray, tau: float) -> np.ndarray:
    """Compute numerically stable softmax weights a_ij = exp(-d_ij / tau) / sum_k exp(-d_ik / tau)."""
    if tau <= 0:
        raise ValueError(f"Temperature tau must be positive, got {tau}")
    d = np.asarray(distances, dtype=np.float64)
    scaled = -d / float(tau)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    denom = np.sum(exp_vals, axis=1, keepdims=True)
    return exp_vals / denom


def compute_effective_sample_size(weights: np.ndarray) -> np.ndarray:
    """Compute Kish effective sample size n_eff = 1 / sum_j a_ij^2."""
    w = np.asarray(weights, dtype=np.float64)
    return 1.0 / np.maximum(np.sum(w ** 2, axis=1), 1e-12)


def build_knn_neighborhood(
    dist_matrix: np.ndarray,
    k: int,
    tau: float,
    query_episode_ids: Optional[Sequence[str]] = None,
    ref_episode_ids: Optional[Sequence[str]] = None,
) -> NeighborhoodResult:
    """Select K nearest neighbors from Reference and compute softmax weights."""
    assert_disjoint_episode_ids(query_episode_ids, ref_episode_ids)

    dist = np.asarray(dist_matrix, dtype=np.float64)
    if dist.ndim != 2:
        raise ValueError(f"Expected 2D distance matrix, got shape {dist.shape}")
    n_query, n_ref = dist.shape
    if k <= 0 or k > n_ref:
        raise ValueError(f"k={k} must be in [1, {n_ref}]")

    if k == n_ref:
        knn_idx = np.argsort(dist, axis=1)
    else:
        part = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
        part_dists = np.take_along_axis(dist, part, axis=1)
        order = np.argsort(part_dists, axis=1)
        knn_idx = np.take_along_axis(part, order, axis=1)

    knn_dists = np.take_along_axis(dist, knn_idx, axis=1)
    weights = compute_softmax_weights(knn_dists, tau=tau)
    n_eff = compute_effective_sample_size(weights)
    return NeighborhoodResult(
        indices=knn_idx.astype(np.int64),
        distances=knn_dists,
        weights=weights,
        n_eff=n_eff,
    )


def select_best_tau_on_validation(
    val_dist_matrix: np.ndarray,
    val_futures: np.ndarray,
    ref_futures: np.ndarray,
    k: int,
    tau_candidates: Sequence[float],
    val_episode_ids: Optional[Sequence[str]] = None,
    ref_episode_ids: Optional[Sequence[str]] = None,
) -> Tuple[float, Dict[float, float]]:
    """Select temperature tau minimizing mean Validation Energy Score."""
    assert_disjoint_episode_ids(val_episode_ids, ref_episode_ids)

    scores: Dict[float, float] = {}
    best_tau = float(tau_candidates[0])
    best_es = float("inf")

    for tau in tau_candidates:
        tau_f = float(tau)
        nb = build_knn_neighborhood(val_dist_matrix, k=k, tau=tau_f)
        nb_futures = ref_futures[nb.indices]  # (N_val, K, H, D)
        es_vals = compute_energy_score_batch(nb_futures, nb.weights, val_futures)
        mean_es = float(np.mean(es_vals))
        scores[tau_f] = mean_es
        if mean_es < best_es:
            best_es = mean_es
            best_tau = tau_f

    return best_tau, scores
