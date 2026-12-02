"""Quantile Score (QS) with exact closed-form Gaussian & Student-t expected Pinball Loss.

Theoretical scope disclosure:
    A finite grid of quantile levels tau_1, ..., tau_M cannot uniquely identify an entire
    continuous distribution. QS is used here as a quantile-resolved diagnostic score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.special import ndtr, stdtr
from scipy.stats import norm, t as student_t

from experiments.mvp1_3_structure_scoring.src.oracle.posterior_cdf import (
    MarginalScenarioParams,
    build_marginal_scenario_params,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior_quantile import (
    invert_marginal_mixture_quantiles,
)


def pinball_loss(y: np.ndarray, q: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Standard pinball loss rho_tau(y - q) = (y - q) * (tau - 1_{y < q})."""
    diff = np.asarray(y, dtype=np.float64) - np.asarray(q, dtype=np.float64)
    return diff * (np.asarray(tau, dtype=np.float64) - (diff < 0.0).astype(np.float64))


def gaussian_expected_pinball_loss(
    q: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    tau: np.ndarray,
) -> np.ndarray:
    """Exact closed-form E_{Y ~ N(mu, sigma^2)}[rho_tau(Y - q)] in float64.

    Formula:
        a = (q - mu) / sigma
        U(q) = sigma * phi(a) + (mu - q) * (1 - Phi(a))
        L(q) = (q - mu) * Phi(a) + sigma * phi(a)
        E[rho_tau(Y - q)] = tau * U(q) + (1 - tau) * L(q)
    """
    q64 = np.asarray(q, dtype=np.float64)
    mu64 = np.asarray(mu, dtype=np.float64)
    s64 = np.asarray(sigma, dtype=np.float64)
    t64 = np.asarray(tau, dtype=np.float64)

    a = (q64 - mu64) / s64
    phi_a = norm.pdf(a)
    Phi_a = ndtr(a)
    U = s64 * phi_a + (mu64 - q64) * (1.0 - Phi_a)
    L = (q64 - mu64) * Phi_a + s64 * phi_a
    return t64 * U + (1.0 - t64) * L


def student_t_expected_pinball_loss(
    q: np.ndarray,
    mu: np.ndarray,
    scale: np.ndarray,
    nu: float,
    tau: np.ndarray,
) -> np.ndarray:
    """Exact closed-form E_{Y ~ t_nu(mu, scale)}[rho_tau(Y - q)] in float64.

    Formula:
        a = (q - mu) / scale
        J_nu(a) = ((nu + a^2) / (nu - 1)) * f_nu(a)
        U(q) = scale * [J_nu(a) - a * (1 - F_nu(a))]
        L(q) = scale * [a * F_nu(a) + J_nu(a)]
        E[rho_tau(Y - q)] = tau * U(q) + (1 - tau) * L(q)
    """
    nu64 = float(nu)
    if nu64 <= 1.0:
        raise ValueError(f"Expected Pinball Loss for Student-t requires nu > 1, got {nu64}")
    q64 = np.asarray(q, dtype=np.float64)
    mu64 = np.asarray(mu, dtype=np.float64)
    s64 = np.asarray(scale, dtype=np.float64)
    t64 = np.asarray(tau, dtype=np.float64)

    a = (q64 - mu64) / s64
    f_a = student_t.pdf(a, df=nu64)
    F_a = stdtr(nu64, a)
    J_a = ((nu64 + a * a) / (nu64 - 1.0)) * f_a
    U = s64 * (J_a - a * (1.0 - F_a))
    L = s64 * (a * F_a + J_a)
    return t64 * U + (1.0 - t64) * L


def compute_component_expected_pinball_tensor(
    quantiles_ndl: np.ndarray,
    marg_params: MarginalScenarioParams,
    taus: np.ndarray,
) -> np.ndarray:
    """Compute E_{Y_d ~ P_k}[rho_{tau_l}(Y_d - q_{i,d,l})] averaged over coordinates d.

    Args:
        quantiles_ndl: shape (N, 1, L) if homogeneous else (N, D_Y, L)
        marg_params: MarginalScenarioParams
        taus: shape (L,)

    Returns:
        E_nlk: shape (N, L, K) float64 — coordinate-averaged expected pinball loss for
               forecast i (quantiles_ndl[i]) evaluated under pure component k at level tau_l.
    """
    n_samples, n_d, l_pts = quantiles_ndl.shape
    k_states = marg_params.n_states
    t_row = np.asarray(taus, dtype=np.float64)[None, None, :]  # (1, 1, L)
    e_nlk = np.empty((n_samples, l_pts, k_states), dtype=np.float64)

    for k in range(k_states):
        if n_d == 1 and marg_params.homogeneous_across_coords:
            mu_k = marg_params.means[k, :1][None, :, None]
            sc_k = marg_params.scales[k, :1][None, :, None]
        else:
            mu_k = marg_params.means[k][None, :, None]
            sc_k = marg_params.scales[k][None, :, None]

        nu_k = marg_params.nus[k]
        if nu_k is None:
            loss_ndl = gaussian_expected_pinball_loss(quantiles_ndl, mu_k, sc_k, t_row)
        else:
            loss_ndl = student_t_expected_pinball_loss(quantiles_ndl, mu_k, sc_k, float(nu_k), t_row)
        # Average uniformly across coordinates d
        e_nlk[:, :, k] = np.mean(loss_ndl, axis=1)

    return e_nlk


def symmetric_divergence_from_expected_scores(
    q1: np.ndarray,
    e1_nk: np.ndarray,
    q2: np.ndarray,
    e2_nk: np.ndarray,
    neg_tol: float = 1e-9,
) -> Tuple[np.ndarray, float]:
    """Compute exact symmetric proper-score divergence via O(N1*N2*K) matrix multiplication:

        E_{P_j}[S(P_i, Y)] = q_j^T e_i
        D(P_i, P_j) = 0.5 * [ (q_j^T e_i - q_j^T e_j) + (q_i^T e_j - q_i^T e_i) ]
    """
    q1_64 = np.asarray(q1, dtype=np.float64)
    q2_64 = np.asarray(q2, dtype=np.float64)
    if q1_64.ndim == 1:
        q1_64 = q1_64[None, :]
    if q2_64.ndim == 1:
        q2_64 = q2_64[None, :]

    # S_ij_under_j = E_{P_j}[S(P_i, Y)] = (e1 @ q2^T)_{i,j}
    cross_1_under_2 = e1_nk @ q2_64.T
    self_2 = np.sum(q2_64 * e2_nk, axis=1)  # (N2,)

    # S_ji_under_i = E_{P_i}[S(P_j, Y)] = (q1 @ e2^T)_{i,j}
    cross_2_under_1 = q1_64 @ e2_nk.T
    self_1 = np.sum(q1_64 * e1_nk, axis=1)  # (N1,)

    raw = 0.5 * ((cross_1_under_2 - self_2[None, :]) + (cross_2_under_1 - self_1[:, None]))
    min_raw = float(np.min(raw))
    if min_raw < -neg_tol:
        raise ValueError(
            f"Proper-score divergence encountered negative value {min_raw:.3e} < -{neg_tol:.1e}"
        )
    cleaned = np.where(raw < 0.0, 0.0, raw)
    return cleaned, min_raw


@dataclass
class QuantileScoreDivergenceResult:
    """Total QS divergence matrix and per-quantile-level divergence breakdown."""

    divergence: np.ndarray                  # (N1, N2) float64
    per_tau_divergences: Dict[float, np.ndarray]
    max_cdf_error: float
    min_raw_value: float


def quantile_score_divergence_matrix(
    q1: np.ndarray,
    q2: np.ndarray,
    generator,
    taus: Sequence[float] = (0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99),
    tau_weights: Optional[Sequence[float]] = None,
    marg_params: Optional[MarginalScenarioParams] = None,
    neg_tol: float = 1e-9,
    same_inputs: bool = False,
) -> QuantileScoreDivergenceResult:
    """Compute exact analytic symmetric Quantile Score divergence D_QS(P_i, P_j)."""
    tau_arr = np.asarray(taus, dtype=np.float64)
    if tau_weights is None:
        a_tau = np.full(len(tau_arr), 1.0 / len(tau_arr), dtype=np.float64)
    else:
        a_tau = np.asarray(tau_weights, dtype=np.float64)
        a_tau = a_tau / np.sum(a_tau)

    mp = marg_params if marg_params is not None else build_marginal_scenario_params(generator)
    inv1 = invert_marginal_mixture_quantiles(q1, mp, tau_arr)
    e1_nlk = compute_component_expected_pinball_tensor(inv1.quantiles, mp, tau_arr)

    if same_inputs:
        e2_nlk = e1_nlk
        max_cdf = inv1.max_cdf_error
    else:
        inv2 = invert_marginal_mixture_quantiles(q2, mp, tau_arr)
        e2_nlk = compute_component_expected_pinball_tensor(inv2.quantiles, mp, tau_arr)
        max_cdf = max(inv1.max_cdf_error, inv2.max_cdf_error)

    # Weighted aggregate over tau
    e1_nk = np.tensordot(e1_nlk, a_tau, axes=([1], [0]))  # (N1, K)
    e2_nk = np.tensordot(e2_nlk, a_tau, axes=([1], [0]))  # (N2, K)
    d_total, min_raw = symmetric_divergence_from_expected_scores(q1, e1_nk, q2, e2_nk, neg_tol=neg_tol)

    per_tau: Dict[float, np.ndarray] = {}
    for li, tv in enumerate(tau_arr):
        d_l, _ = symmetric_divergence_from_expected_scores(
            q1, e1_nlk[:, li, :], q2, e2_nlk[:, li, :], neg_tol=neg_tol
        )
        per_tau[float(tv)] = d_l

    return QuantileScoreDivergenceResult(
        divergence=d_total,
        per_tau_divergences=per_tau,
        max_cdf_error=float(max_cdf),
        min_raw_value=float(min_raw),
    )


def quantile_score_observation(
    quantiles_dl: np.ndarray,
    observation: np.ndarray,
    taus: Sequence[float],
    tau_weights: Optional[Sequence[float]] = None,
) -> float:
    """Compute proper Quantile Score on a realized observation y (smaller is better)."""
    y = np.asarray(observation, dtype=np.float64).reshape(-1, 1)  # (D_Y, 1)
    q = np.asarray(quantiles_dl, dtype=np.float64)
    tau_arr = np.asarray(taus, dtype=np.float64)[None, :]
    a_tau = (
        np.full(len(taus), 1.0 / len(taus), dtype=np.float64)
        if tau_weights is None
        else np.asarray(tau_weights, dtype=np.float64) / np.sum(tau_weights)
    )
    pl = pinball_loss(y, q, tau_arr)  # (D_Y, L)
    return float(np.mean(pl @ a_tau))
