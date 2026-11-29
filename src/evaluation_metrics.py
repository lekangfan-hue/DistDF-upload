"""Evaluation metrics: weighted 1D W2, Oracle Sliced Wasserstein-2, Energy Score, and neighborhood quality."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from src.data_generators import BaseNonStationaryGenerator


def compute_energy_score_batch(
    neighbor_futures: np.ndarray,
    weights: np.ndarray,
    target_futures: np.ndarray,
) -> np.ndarray:
    """Compute Energy Score ES(P_hat_i, Y_i) for a batch of queries.

    Args:
        neighbor_futures: shape (N, K, H, D) or (N, K, F)
        weights: shape (N, K), non-negative rows summing to 1
        target_futures: shape (N, H, D) or (N, F)

    Returns:
        Array of shape (N,) with Energy Score per query (lower is better).
    """
    n_queries = neighbor_futures.shape[0]
    k_neighbors = neighbor_futures.shape[1]
    nf = neighbor_futures.reshape(n_queries, k_neighbors, -1).astype(np.float64)
    tf = target_futures.reshape(n_queries, -1).astype(np.float64)
    w = np.asarray(weights, dtype=np.float64)

    # Term 1: sum_j a_ij ||Y_j - Y_i||_2
    diff_target = nf - tf[:, None, :]
    dist_target = np.linalg.norm(diff_target, axis=2)  # (N, K)
    term1 = np.sum(w * dist_target, axis=1)

    # Term 2: 0.5 * sum_{j,k} a_ij a_ik ||Y_j - Y_k||_2
    # Pairwise distances among K neighbors: (N, K, K)
    diff_pair = nf[:, :, None, :] - nf[:, None, :, :]
    dist_pair = np.linalg.norm(diff_pair, axis=3)
    term2 = 0.5 * np.einsum("ij,ik,ijk->i", w, w, dist_pair)

    return term1 - term2


def weighted_1d_quantiles(
    values: np.ndarray,
    weights: np.ndarray,
    u_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate generalized inverse CDF F^{-1}(u) for a discrete weighted 1D distribution.

    Args:
        values: shape (K,)
        weights: shape (K,), non-negative, sum to 1
        u_grid: shape (Q,), values in (0, 1)

    Returns:
        Quantile values of shape (Q,).
    """
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted)
    cdf[-1] = 1.0  # guard floating-point rounding
    idx = np.searchsorted(cdf, u_grid, side="left")
    idx = np.clip(idx, 0, len(v_sorted) - 1)
    return v_sorted[idx]


def exact_weighted_1d_w2_sq(
    x_vals: np.ndarray,
    x_weights: np.ndarray,
    y_vals: np.ndarray,
    y_weights: np.ndarray,
) -> float:
    """Exact analytical 1D weighted Wasserstein-2 squared distance via merged CDF breakpoints.

    Useful for unit testing the quantile-grid approximation.
    """
    ox = np.argsort(x_vals, kind="mergesort")
    oy = np.argsort(y_vals, kind="mergesort")
    xs, wx = x_vals[ox].astype(np.float64), x_weights[ox].astype(np.float64)
    ys, wy = y_vals[oy].astype(np.float64), y_weights[oy].astype(np.float64)
    wx = wx / np.sum(wx)
    wy = wy / np.sum(wy)

    cdf_x = np.cumsum(wx)
    cdf_y = np.cumsum(wy)
    cdf_x[-1] = 1.0
    cdf_y[-1] = 1.0

    breakpoints = np.unique(np.concatenate(([0.0], cdf_x, cdf_y, [1.0])))
    mids = 0.5 * (breakpoints[:-1] + breakpoints[1:])
    widths = breakpoints[1:] - breakpoints[:-1]
    ix = np.clip(np.searchsorted(cdf_x, mids, side="left"), 0, len(xs) - 1)
    iy = np.clip(np.searchsorted(cdf_y, mids, side="left"), 0, len(ys) - 1)
    return float(np.sum(widths * ((xs[ix] - ys[iy]) ** 2)))


def compute_oracle_sliced_wasserstein2(
    neighbor_futures: np.ndarray,
    weights: np.ndarray,
    oracle_samples: np.ndarray,
    projections: np.ndarray,
    quantile_points: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Oracle Sliced Wasserstein-2 (SW2) and squared SW2 (SW2^2) per query.

    Uses weighted empirical quantiles for the local neighborhood distribution and
    uniform empirical quantiles for the shared Oracle samples across shared random
    projections.

    Returns:
        sw2: array of shape (N,) containing SW2 = sqrt(SW2^2)
        sw2_sq: array of shape (N,) containing SW2^2 = (1/M) sum_m W_2^2(theta_m^T P, theta_m^T Q)
    """
    n_queries = neighbor_futures.shape[0]
    k_neighbors = neighbor_futures.shape[1]
    s_oracle = oracle_samples.shape[1]
    m_proj = projections.shape[0]

    nf = neighbor_futures.reshape(n_queries, k_neighbors, -1).astype(np.float64)
    of = oracle_samples.reshape(n_queries, s_oracle, -1).astype(np.float64)
    proj_t = np.asarray(projections, dtype=np.float64).T  # (HD, M)
    w_all = np.asarray(weights, dtype=np.float64)

    u_grid = (np.arange(quantile_points, dtype=np.float64) + 0.5) / float(quantile_points)
    oracle_q_idx = np.clip(np.floor(u_grid * s_oracle).astype(np.int64), 0, s_oracle - 1)

    sw2_sq = np.empty(n_queries, dtype=np.float64)

    for i in range(n_queries):
        w_i = w_all[i]
        w_i = w_i / np.sum(w_i)

        # Projected arrays: p_proj (K, M), q_proj (S, M)
        p_proj = nf[i] @ proj_t
        q_proj = of[i] @ proj_t

        # Uniform Oracle quantiles across all M projections in one vectorized sort
        q_sorted = np.sort(q_proj, axis=0)
        q_quantiles = q_sorted[oracle_q_idx, :]  # (Q, M)

        # Weighted neighborhood quantiles across all M projections
        p_order = np.argsort(p_proj, axis=0, kind="mergesort")  # (K, M)
        p_sorted = np.take_along_axis(p_proj, p_order, axis=0)  # (K, M)
        w_sorted = w_i[p_order]                                 # (K, M)
        cdf_p = np.cumsum(w_sorted, axis=0)
        cdf_p[-1, :] = 1.0

        p_quantiles = np.empty((quantile_points, m_proj), dtype=np.float64)
        for m in range(m_proj):
            idx = np.searchsorted(cdf_p[:, m], u_grid, side="left")
            idx = np.clip(idx, 0, k_neighbors - 1)
            p_quantiles[:, m] = p_sorted[idx, m]

        w2_sq_per_proj = np.mean((p_quantiles - q_quantiles) ** 2, axis=0)
        sw2_sq[i] = float(np.mean(w2_sq_per_proj))

    sw2 = np.sqrt(np.maximum(sw2_sq, 0.0))
    return sw2, sw2_sq


def compute_neighborhood_quality(
    neighbor_indices: np.ndarray,
    weights: np.ndarray,
    neighbor_futures: np.ndarray,
    oracle_samples: np.ndarray,
    query_latent_params: List[Dict[str, Any]],
    ref_latent_params: List[Dict[str, Any]],
    generator: BaseNonStationaryGenerator,
) -> Dict[str, np.ndarray]:
    """Compute auxiliary neighborhood quality metrics per query."""
    n_queries, k_neighbors = neighbor_indices.shape
    w = np.asarray(weights, dtype=np.float64)
    n_eff = 1.0 / np.maximum(np.sum(w ** 2, axis=1), 1e-12)

    weighted_latent_dist = np.empty(n_queries, dtype=np.float64)
    regime_scalar = np.empty(n_queries, dtype=np.float64)
    for i in range(n_queries):
        c_q = query_latent_params[i]
        regime_scalar[i] = generator.get_regime_scalar(c_q)
        dists_i = np.array(
            [generator.latent_distance(c_q, ref_latent_params[int(j)]) for j in neighbor_indices[i]],
            dtype=np.float64,
        )
        weighted_latent_dist[i] = float(np.sum(w[i] * dists_i))

    # Distribution moment consistency relative to Oracle P(Y | c)
    nf = neighbor_futures.reshape(n_queries, k_neighbors, -1).astype(np.float64)
    of = oracle_samples.reshape(n_queries, oracle_samples.shape[1], -1).astype(np.float64)

    est_mean = np.einsum("ij,ijd->id", w, nf)
    oracle_mean = np.mean(of, axis=1)
    mean_l2_error = np.linalg.norm(est_mean - oracle_mean, axis=1)

    est_var = np.einsum("ij,ijd->id", w, (nf - est_mean[:, None, :]) ** 2)
    est_std = np.sqrt(np.maximum(est_var, 0.0))
    oracle_std = np.std(of, axis=1)
    std_l2_error = np.linalg.norm(est_std - oracle_std, axis=1)

    return {
        "n_eff": n_eff,
        "weighted_latent_dist": weighted_latent_dist,
        "mean_l2_error": mean_l2_error,
        "std_l2_error": std_l2_error,
        "regime_scalar": regime_scalar,
    }
