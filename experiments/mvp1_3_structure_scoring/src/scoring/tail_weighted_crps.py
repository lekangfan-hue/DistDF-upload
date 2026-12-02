"""Tail-weighted CRPS (TWCRPS) via composite Gauss-Legendre quadrature on [0,0.1], [0.1,0.9], [0.9,1].

Theoretical scope disclosure:
    Because w(tau) = 1 + kappa * 1_{tau <= 0.1 or tau >= 0.9} is strictly positive on (0, 1),
    TWCRPS is strictly proper for univariate marginal distributions, with enhanced sensitivity
    to lower and upper tails. However, coordinate-averaged TWCRPS does NOT identify cross-time
    or cross-variable joint dependence structures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss

from experiments.mvp1_3_structure_scoring.src.oracle.posterior_cdf import (
    MarginalScenarioParams,
    build_marginal_scenario_params,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior_quantile import (
    invert_marginal_mixture_quantiles,
)
from experiments.mvp1_3_structure_scoring.src.scoring.quantile_score import (
    compute_component_expected_pinball_tensor,
    pinball_loss,
    symmetric_divergence_from_expected_scores,
)


@dataclass
class TWCRPSQuadrature:
    """Composite Gauss-Legendre quadrature rule strictly interior to (0, 1)."""

    taus: np.ndarray               # (3 * n_nodes,) strictly in (0, 1)
    int_weights: np.ndarray        # 2 * w(tau) * d_tau integration weights
    raw_dtau: np.ndarray           # plain d_tau weights (without 2*w(tau))
    lower_mask: np.ndarray         # bool mask for [0, tail_threshold]
    body_mask: np.ndarray          # bool mask for [tail_threshold, 1 - tail_threshold]
    upper_mask: np.ndarray         # bool mask for [1 - tail_threshold, 1]
    kappa: float
    tail_threshold: float
    nodes_per_interval: int


def build_twcrps_quadrature(
    tail_threshold: float = 0.10,
    kappa: float = 4.0,
    nodes_per_interval: int = 32,
) -> TWCRPSQuadrature:
    """Construct composite Gauss-Legendre rule on [0, t], [t, 1-t], [1-t, 1]."""
    if not (0.0 < tail_threshold < 0.5):
        raise ValueError(f"tail_threshold must be in (0, 0.5), got {tail_threshold}")
    if kappa < 0.0:
        raise ValueError(f"kappa must be >= 0, got {kappa}")

    x_std, w_std = leggauss(int(nodes_per_interval))  # on [-1, 1], strictly interior
    intervals = [
        (0.0, tail_threshold, 1.0 + float(kappa)),
        (tail_threshold, 1.0 - tail_threshold, 1.0),
        (1.0 - tail_threshold, 1.0, 1.0 + float(kappa)),
    ]

    taus_list = []
    dtau_list = []
    intw_list = []
    region_list = []
    for r_idx, (a, b, w_val) in enumerate(intervals):
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        t_nodes = mid + half * x_std
        dt = half * w_std
        taus_list.append(t_nodes)
        dtau_list.append(dt)
        intw_list.append(2.0 * w_val * dt)
        region_list.append(np.full(len(t_nodes), r_idx, dtype=np.int64))

    taus = np.concatenate(taus_list)
    raw_dtau = np.concatenate(dtau_list)
    int_weights = np.concatenate(intw_list)
    regions = np.concatenate(region_list)

    if np.any((taus <= 0.0) | (taus >= 1.0)):
        raise RuntimeError("Quadrature generated non-interior quantile endpoints!")

    return TWCRPSQuadrature(
        taus=taus,
        int_weights=int_weights,
        raw_dtau=raw_dtau,
        lower_mask=(regions == 0),
        body_mask=(regions == 1),
        upper_mask=(regions == 2),
        kappa=float(kappa),
        tail_threshold=float(tail_threshold),
        nodes_per_interval=int(nodes_per_interval),
    )


@dataclass
class TWCRPSDivergenceResult:
    """Total TWCRPS divergence plus separate lower-tail, body, and upper-tail components."""

    divergence: np.ndarray           # (N1, N2) total
    lower_tail_div: np.ndarray       # (N1, N2) [0, 0.1]
    body_div: np.ndarray             # (N1, N2) [0.1, 0.9]
    upper_tail_div: np.ndarray       # (N1, N2) [0.9, 1.0]
    max_cdf_error: float
    min_raw_value: float


def twcrps_divergence_matrix(
    q1: np.ndarray,
    q2: np.ndarray,
    generator,
    quad: Optional[TWCRPSQuadrature] = None,
    marg_params: Optional[MarginalScenarioParams] = None,
    neg_tol: float = 1e-9,
    same_inputs: bool = False,
) -> TWCRPSDivergenceResult:
    """Compute exact composite Gauss-Legendre symmetric TWCRPS divergence D_TW(P_i, P_j)."""
    qr = quad if quad is not None else build_twcrps_quadrature()
    mp = marg_params if marg_params is not None else build_marginal_scenario_params(generator)

    inv1 = invert_marginal_mixture_quantiles(q1, mp, qr.taus)
    e1_nlk = compute_component_expected_pinball_tensor(inv1.quantiles, mp, qr.taus)

    if same_inputs:
        e2_nlk = e1_nlk
        max_cdf = inv1.max_cdf_error
    else:
        inv2 = invert_marginal_mixture_quantiles(q2, mp, qr.taus)
        e2_nlk = compute_component_expected_pinball_tensor(inv2.quantiles, mp, qr.taus)
        max_cdf = max(inv1.max_cdf_error, inv2.max_cdf_error)

    # Total & decomposed regional expectations
    e1_tot = np.tensordot(e1_nlk, qr.int_weights, axes=([1], [0]))
    e2_tot = np.tensordot(e2_nlk, qr.int_weights, axes=([1], [0]))
    d_tot, min_raw = symmetric_divergence_from_expected_scores(q1, e1_tot, q2, e2_tot, neg_tol=neg_tol)

    def _region_div(mask: np.ndarray) -> np.ndarray:
        w_r = qr.int_weights[mask]
        e1_r = np.tensordot(e1_nlk[:, mask, :], w_r, axes=([1], [0]))
        e2_r = np.tensordot(e2_nlk[:, mask, :], w_r, axes=([1], [0]))
        d_r, _ = symmetric_divergence_from_expected_scores(q1, e1_r, q2, e2_r, neg_tol=neg_tol)
        return d_r

    return TWCRPSDivergenceResult(
        divergence=d_tot,
        lower_tail_div=_region_div(qr.lower_mask),
        body_div=_region_div(qr.body_mask),
        upper_tail_div=_region_div(qr.upper_mask),
        max_cdf_error=float(max_cdf),
        min_raw_value=float(min_raw),
    )


def twcrps_observation_and_decomposition(
    quantiles_dl: np.ndarray,
    observation: np.ndarray,
    quad: TWCRPSQuadrature,
) -> Dict[str, float]:
    """Evaluate proper TWCRPS on a single observation y with lower/body/upper decomposition."""
    y = np.asarray(observation, dtype=np.float64).reshape(-1, 1)
    q = np.asarray(quantiles_dl, dtype=np.float64)
    pl = pinball_loss(y, q, quad.taus[None, :])  # (D_Y, L)
    return {
        "twcrps_total": float(np.mean(pl @ quad.int_weights)),
        "twcrps_lower": float(np.mean(pl[:, quad.lower_mask] @ quad.int_weights[quad.lower_mask])),
        "twcrps_body": float(np.mean(pl[:, quad.body_mask] @ quad.int_weights[quad.body_mask])),
        "twcrps_upper": float(np.mean(pl[:, quad.upper_mask] @ quad.int_weights[quad.upper_mask])),
    }


def empirical_local_twcrps_divergence(
    weights: np.ndarray,
    ref_futures: np.ndarray,
    true_posteriors: np.ndarray,
    generator,
    quad: TWCRPSQuadrature,
    marg_params: Optional[MarginalScenarioParams] = None,
    device: Optional[object] = None,
) -> Dict[str, np.ndarray]:
    """Compute exact expected TWCRPS excess E_{Y ~ P_true}[TW(P_hat, Y) - TW(P_true, Y)] per query.

    Measures how closely the weighted empirical local predictive distribution P_hat(Y|X_i)
    matches the exact analytical posterior P(Y|X_i) under TWCRPS (decomposed into total, lower, upper).
    """
    import torch

    mp = marg_params if marg_params is not None else build_marginal_scenario_params(generator)
    w = np.asarray(weights, dtype=np.float64)  # (N_q, N_r)
    rf = np.asarray(ref_futures, dtype=np.float64).reshape(ref_futures.shape[0], -1)  # (N_r, D_Y)
    n_q, n_r = w.shape
    d_y = rf.shape[1]
    l_pts = len(quad.taus)

    dev = device if (device is not None and isinstance(device, torch.device)) else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    w_t = torch.as_tensor(w, dtype=torch.float64, device=dev)  # (N_q, N_r)
    rf_t = torch.as_tensor(rf, dtype=torch.float64, device=dev)  # (N_r, D_Y)
    taus_t = torch.as_tensor(quad.taus, dtype=torch.float64, device=dev).unsqueeze(0).expand(n_q, l_pts).contiguous()

    # Vectorized GPU float64 searchsorted over all N_q queries per coordinate d
    emp_q_t = torch.empty((n_q, d_y, l_pts), dtype=torch.float64, device=dev)
    for d in range(d_y):
        s_vals, order = torch.sort(rf_t[:, d], stable=True)
        cdf = torch.cumsum(w_t[:, order], dim=1)
        cdf[:, -1] = 1.0
        idx = torch.searchsorted(cdf, taus_t, right=False).clamp(0, n_r - 1)
        emp_q_t[:, d, :] = s_vals[idx]
    emp_q = emp_q_t.cpu().numpy()

    # Evaluate E_{Y ~ P_true(X_i)}[TW(P_hat, Y)] via exact analytic component expectations
    e_hat_nlk = compute_component_expected_pinball_tensor(emp_q, mp, quad.taus)
    inv_true = invert_marginal_mixture_quantiles(true_posteriors, mp, quad.taus)
    e_true_nlk = compute_component_expected_pinball_tensor(inv_true.quantiles, mp, quad.taus)

    q_p = np.asarray(true_posteriors, dtype=np.float64)

    def _excess(mask: Optional[np.ndarray] = None) -> np.ndarray:
        if mask is None:
            wt = quad.int_weights
            eh = np.tensordot(e_hat_nlk, wt, axes=([1], [0]))  # (N_q, K)
            et = np.tensordot(e_true_nlk, wt, axes=([1], [0]))
        else:
            wt = quad.int_weights[mask]
            eh = np.tensordot(e_hat_nlk[:, mask, :], wt, axes=([1], [0]))
            et = np.tensordot(e_true_nlk[:, mask, :], wt, axes=([1], [0]))
        ex = np.sum(q_p * (eh - et), axis=1)
        return np.maximum(ex, 0.0)

    return {
        "local_twcrps_excess": _excess(None),
        "local_twcrps_lower_excess": _excess(quad.lower_mask),
        "local_twcrps_upper_excess": _excess(quad.upper_mask),
    }
