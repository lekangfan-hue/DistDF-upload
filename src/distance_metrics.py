"""Pairwise distance computations for the four compared methods."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from src.feature_extractor import FeatureBundle


def _weighted_sq_euclidean(q: np.ndarray, r: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute sum_k w_k * (q_{i,k} - r_{j,k})^2 stably in float64."""
    q64 = np.asarray(q, dtype=np.float64)
    r64 = np.asarray(r, dtype=np.float64)
    w64 = np.asarray(weights, dtype=np.float64)
    if np.any(w64 < -1e-12):
        raise ValueError("Distance weights must be non-negative.")
    w64 = np.maximum(w64, 0.0)
    q_norm = (q64 ** 2) @ w64
    r_norm = (r64 ** 2) @ w64
    cross = (q64 * w64[None, :]) @ r64.T
    dist = q_norm[:, None] + r_norm[None, :] - 2.0 * cross
    return np.maximum(dist, 0.0)


def compute_euclidean_distance(q_time: np.ndarray, r_time: np.ndarray) -> np.ndarray:
    """Method 1: d_E(i, j) = (1 / (L*D)) * ||F_i^{time} - F_j^{time}||_2^2."""
    d_t = q_time.shape[1]
    w = np.full(d_t, 1.0 / d_t, dtype=np.float64)
    return _weighted_sq_euclidean(q_time, r_time, w)


def compute_stft_distance(q_freq: np.ndarray, r_freq: np.ndarray) -> np.ndarray:
    """Method 2: d_F(i, j) = (1 / d_F) * ||F_i^{freq} - F_j^{freq}||_2^2."""
    d_f = q_freq.shape[1]
    w = np.full(d_f, 1.0 / d_f, dtype=np.float64)
    return _weighted_sq_euclidean(q_freq, r_freq, w)


def compute_concat_euclidean_distance(
    q_time: np.ndarray,
    q_freq: np.ndarray,
    r_time: np.ndarray,
    r_freq: np.ndarray,
) -> np.ndarray:
    """Method 3: d_C(i, j) = 0.5 * d_time(i, j) + 0.5 * d_freq(i, j)."""
    return 0.5 * compute_euclidean_distance(q_time, r_time) + 0.5 * compute_stft_distance(q_freq, r_freq)


def compute_learned_distance(
    q_time: np.ndarray,
    q_freq: np.ndarray,
    r_time: np.ndarray,
    r_freq: np.ndarray,
    lambda_t: float,
    lambda_f: float,
    p_t: np.ndarray,
    p_f: np.ndarray,
) -> np.ndarray:
    """Method 4: Two-level non-negative diagonal Mahalanobis distance.

    d_L(i, j) = lambda_t * sum_k p_{t,k} (F_{t,i,k} - F_{t,j,k})^2
              + lambda_f * sum_k p_{f,k} (F_{f,i,k} - F_{f,j,k})^2
    """
    d_time = _weighted_sq_euclidean(q_time, r_time, p_t)
    d_freq = _weighted_sq_euclidean(q_freq, r_freq, p_f)
    return float(lambda_t) * d_time + float(lambda_f) * d_freq


def compute_distance_matrix(
    method: str,
    query_bundle: FeatureBundle,
    ref_bundle: FeatureBundle,
    learned_params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Unified distance matrix interface returning shape (N_query, N_ref)."""
    if method == "euclidean":
        return compute_euclidean_distance(query_bundle.time_features, ref_bundle.time_features)
    if method == "stft":
        return compute_stft_distance(query_bundle.freq_features, ref_bundle.freq_features)
    if method == "concat_euclidean":
        return compute_concat_euclidean_distance(
            query_bundle.time_features,
            query_bundle.freq_features,
            ref_bundle.time_features,
            ref_bundle.freq_features,
        )
    if method == "future_score_learned":
        if learned_params is None:
            raise ValueError("learned_params is required for future_score_learned.")
        return compute_learned_distance(
            query_bundle.time_features,
            query_bundle.freq_features,
            ref_bundle.time_features,
            ref_bundle.freq_features,
            lambda_t=float(learned_params["lambda_t"]),
            lambda_f=float(learned_params["lambda_f"]),
            p_t=np.asarray(learned_params["p_t"], dtype=np.float64),
            p_f=np.asarray(learned_params["p_f"], dtype=np.float64),
        )
    raise ValueError(f"Unknown distance method: {method}")
