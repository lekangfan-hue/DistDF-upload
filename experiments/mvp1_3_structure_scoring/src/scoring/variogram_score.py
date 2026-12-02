"""Variogram Score (VS, p=1) with exact closed-form Gaussian & centered Student-t absolute moments.

Theoretical scope disclosure:
    Variogram Score is sensitive to pairwise temporal/cross-variable dependence structures,
    but is NOT a strictly proper scoring rule for full joint distributions (it depends only
    on pairwise absolute-difference moments E|Y_a - Y_b|^p).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf, gammaln


@dataclass
class VariogramPairSpec:
    """Specification of coordinate pairs (a, b) and normalized weights w_{ab}."""

    idx_a: np.ndarray              # (N_pairs,) int64 flattened indices in [0, H*C_Y)
    idx_b: np.ndarray              # (N_pairs,) int64
    weights: np.ndarray            # (N_pairs,) float64 summing to 1.0
    pair_groups: List[str]         # label per pair, e.g. 'lag_1', 'lag_2', ..., 'cross_var'
    group_masks: Dict[str, np.ndarray]


def build_variogram_pairs(
    H: int = 32,
    C_Y: int = 4,
    temporal_lags: Sequence[int] = (1, 2, 4, 8, 16),
    normalize_per_lag: bool = True,
    include_cross_variable: bool = False,
    cross_variable_weight: float = 0.25,
) -> VariogramPairSpec:
    """Build same-variable temporal lag pairs (and optional same-time cross-variable pairs).

    When normalize_per_lag=True, every lag group h receives equal aggregate weight so
    short lags (which have more pairs) do not dominate long lags.
    """
    idx_a_list: List[int] = []
    idx_b_list: List[int] = []
    w_list: List[float] = []
    grp_list: List[str] = []

    valid_lags = [int(h) for h in temporal_lags if 0 < int(h) < H]
    if not valid_lags:
        raise ValueError("No valid temporal lags for given H.")

    total_temp_weight = (1.0 - float(cross_variable_weight)) if (include_cross_variable and C_Y > 1) else 1.0
    lag_groups: Dict[int, List[Tuple[int, int]]] = {}
    for h in valid_lags:
        pairs_h = []
        for t in range(H - h):
            for c in range(C_Y):
                a = t * C_Y + c
                b = (t + h) * C_Y + c
                pairs_h.append((a, b))
        lag_groups[h] = pairs_h

    n_lags = len(valid_lags)
    total_temp_pairs = sum(len(v) for v in lag_groups.values())
    for h in valid_lags:
        pairs_h = lag_groups[h]
        if normalize_per_lag:
            w_each = total_temp_weight / (float(n_lags) * float(len(pairs_h)))
        else:
            w_each = total_temp_weight / float(total_temp_pairs)
        for a, b in pairs_h:
            idx_a_list.append(a)
            idx_b_list.append(b)
            w_list.append(w_each)
            grp_list.append(f"lag_{h}")

    if include_cross_variable and C_Y > 1:
        cross_pairs = []
        for t in range(H):
            for c1 in range(C_Y):
                for c2 in range(c1 + 1, C_Y):
                    cross_pairs.append((t * C_Y + c1, t * C_Y + c2))
        w_cross = float(cross_variable_weight) / float(len(cross_pairs))
        for a, b in cross_pairs:
            idx_a_list.append(a)
            idx_b_list.append(b)
            w_list.append(w_cross)
            grp_list.append("cross_var")

    idx_a = np.asarray(idx_a_list, dtype=np.int64)
    idx_b = np.asarray(idx_b_list, dtype=np.int64)
    weights = np.asarray(w_list, dtype=np.float64)
    weights = weights / np.sum(weights)

    unique_groups = sorted(set(grp_list))
    group_masks = {g: np.array([lbl == g for lbl in grp_list], dtype=bool) for g in unique_groups}
    return VariogramPairSpec(
        idx_a=idx_a,
        idx_b=idx_b,
        weights=weights,
        pair_groups=grp_list,
        group_masks=group_masks,
    )


def gaussian_abs_moment_order1(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Exact E|Z| for Z ~ N(mu, sigma^2) in float64 (folded normal first moment)."""
    mu64 = np.asarray(mu, dtype=np.float64)
    sig64 = np.asarray(sigma, dtype=np.float64)
    if np.any(sig64 < 0.0):
        raise ValueError("Gaussian std sigma must be non-negative.")

    out = np.abs(mu64).copy()
    pos = sig64 > 0.0
    if np.any(pos):
        m = mu64[pos]
        s = sig64[pos]
        z = np.abs(m) / (np.sqrt(2.0) * s)
        out[pos] = s * np.sqrt(2.0 / np.pi) * np.exp(-0.5 * (m / s) ** 2) + np.abs(m) * erf(z)
    return out


def centered_student_t_abs_moment(
    scale: np.ndarray,
    nu: float,
    p: float = 1.0,
) -> np.ndarray:
    """Exact E|Z|^p for centered Z ~ t_nu(0, scale) using float64 log-gamma.

    Strictly validates nu > 2 and p == 1.0 (or 0 < p < nu).
    """
    nu64 = float(nu)
    p64 = float(p)
    if nu64 <= 2.0:
        raise ValueError(f"Centered Student-t requires nu > 2 for finite covariance standardization, got nu={nu64}")
    if not (0.0 < p64 < nu64):
        raise ValueError(f"Moment order p={p64} must satisfy 0 < p < nu={nu64}")
    s64 = np.asarray(scale, dtype=np.float64)
    if np.any(s64 < 0.0):
        raise ValueError("Student-t scale must be non-negative.")

    log_const = (
        0.5 * p64 * np.log(nu64)
        + gammaln(0.5 * (p64 + 1.0))
        + gammaln(0.5 * (nu64 - p64))
        - 0.5 * np.log(np.pi)
        - gammaln(0.5 * nu64)
    )
    return (s64 ** p64) * np.exp(log_const)


def precompute_component_variogram_moments(
    generator,
    pair_spec: VariogramPairSpec,
    p: float = 1.0,
) -> np.ndarray:
    """Exact analytic m_{k, ab} = E[|Y_a - Y_b|^p | z=k] of shape (K, N_pairs) in float64."""
    if abs(float(p) - 1.0) > 1e-12:
        raise ValueError(f"Analytic Gaussian folded moment currently requires p=1.0, got p={p}")

    k_states = int(generator.n_states)
    n_pairs = len(pair_spec.idx_a)
    ia = pair_spec.idx_a
    ib = pair_spec.idx_b
    moments = np.empty((k_states, n_pairs), dtype=np.float64)

    for k in range(k_states):
        mu_k = np.asarray(generator.component_means[k], dtype=np.float64)
        cov_k = np.asarray(generator.component_covs[k], dtype=np.float64)
        nu_k = generator.component_nus[k]

        diff_mu = mu_k[ia] - mu_k[ib]
        diff_var = cov_k[ia, ia] + cov_k[ib, ib] - 2.0 * cov_k[ia, ib]
        diff_var = np.maximum(diff_var, 0.0)
        diff_std = np.sqrt(diff_var)

        if nu_k is None:
            moments[k] = gaussian_abs_moment_order1(diff_mu, diff_std)
        else:
            if np.max(np.abs(diff_mu)) > 1e-12:
                raise NotImplementedError(
                    "Non-centered Student-t absolute moment is not permitted via centered formula; "
                    "implement dedicated non-centered integration first."
                )
            nu_f = float(nu_k)
            if nu_f <= 2.0:
                raise ValueError(f"Student-t requires nu > 2, got {nu_f}")
            # Scale of linear projection (Y_a - Y_b) is sqrt((nu-2)/nu * Var(Y_a - Y_b))
            scale_ab = np.sqrt(((nu_f - 2.0) / nu_f) * diff_var)
            moments[k] = centered_student_t_abs_moment(scale_ab, nu_f, p=1.0)

    return moments


def variogram_score_observation(
    expected_moments: np.ndarray,
    observation: np.ndarray,
    pair_spec: VariogramPairSpec,
    p: float = 1.0,
) -> float:
    """Compute proper Variogram Score VS_p(F, y) on a single observation (smaller is better)."""
    y = np.asarray(observation, dtype=np.float64).reshape(-1)
    obs_diff = np.abs(y[pair_spec.idx_a] - y[pair_spec.idx_b]) ** float(p)
    m_pred = np.asarray(expected_moments, dtype=np.float64)
    return float(np.sum(pair_spec.weights * ((obs_diff - m_pred) ** 2)))


def empirical_variogram_moments(
    weights: np.ndarray,
    ref_futures: np.ndarray,
    pair_spec: VariogramPairSpec,
    p: float = 1.0,
) -> np.ndarray:
    """Compute weighted empirical expected pairwise moments m_{hat_P, ab} of shape (N_query, N_pairs)."""
    w = np.asarray(weights, dtype=np.float64)
    rf = np.asarray(ref_futures, dtype=np.float64).reshape(ref_futures.shape[0], -1)
    ref_diff = np.abs(rf[:, pair_spec.idx_a] - rf[:, pair_spec.idx_b]) ** float(p)  # (N_ref, N_pairs)
    return w @ ref_diff  # (N_query, N_pairs)


def variogram_score_divergence_matrix(
    q1: np.ndarray,
    q2: np.ndarray,
    comp_moments: np.ndarray,
    weights: np.ndarray,
    neg_tol: float = 1e-9,
) -> Tuple[np.ndarray, float]:
    """Exact analytic symmetric Variogram Score divergence:
        D_VS(P_i, P_j) = sum_{a,b} w_{ab} (m_{P_i, ab} - m_{P_j, ab})^2
    which is identically a squared Euclidean distance in weighted moment space.
    """
    q1_64 = np.asarray(q1, dtype=np.float64)
    q2_64 = np.asarray(q2, dtype=np.float64)
    if q1_64.ndim == 1:
        q1_64 = q1_64[None, :]
    if q2_64.ndim == 1:
        q2_64 = q2_64[None, :]

    sqrt_w = np.sqrt(np.maximum(np.asarray(weights, dtype=np.float64), 0.0))
    m1 = (q1_64 @ comp_moments) * sqrt_w[None, :]
    m2 = (q2_64 @ comp_moments) * sqrt_w[None, :]

    n1 = np.sum(m1 ** 2, axis=1)
    n2 = np.sum(m2 ** 2, axis=1)
    raw = n1[:, None] + n2[None, :] - 2.0 * (m1 @ m2.T)
    min_raw = float(np.min(raw))
    if min_raw < -neg_tol:
        raise ValueError(f"VS divergence negative value {min_raw:.3e} exceeds tolerance -{neg_tol:.1e}")
    cleaned = np.where(raw < 0.0, 0.0, raw)
    return cleaned, min_raw
