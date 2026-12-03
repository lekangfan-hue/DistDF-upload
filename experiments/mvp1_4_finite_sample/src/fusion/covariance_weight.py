"""F5: Covariance-Aware Simplex Minimum-Variance Fusion (Section 9 F5).

Solves:
    lambda* = argmin_{lambda in Delta} lambda^T Sigma_hat_e lambda
    Delta = { lambda : lambda_s >= 0, sum_s lambda_s = 1 }

Explicitly separates:
  1. F5_covariance_feasible (Deployable, ZERO Oracle):
       Uses Calibration within-pair replicate error covariance Sigma_hat_e^{rep}
       (where true Oracle cancels out identically: D_hat_{p,r} - mean_r D_hat_{p,r} == e_tilde_{p,r}!).
  2. F5_covariance_oracle_ub (Oracle-assisted Upper Bound):
       Uses Calibration uncentered Oracle error covariance M_e = E[e e^T] (capturing bias + variance)
       with zero-signal protection.
  3. F5_covariance_bias_corr:
       Applies Calibration-estimated scalar bias correction before covariance-optimal weighting.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.optimize import minimize

from experiments.mvp1_4_finite_sample.src.analysis.error_covariance import (
    compute_error_covariance,
)
from experiments.mvp1_4_finite_sample.src.fusion.equal_weight import project_to_simplex


def solve_min_variance_simplex(
    sigma_e: np.ndarray,
    ridge_eps: float = 1.0e-8,
    allowed_mask: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Solve convex QP min_{w in Delta} w^T (Sigma + ridge*I) w via multi-start SLSQP."""
    cov = np.asarray(sigma_e, dtype=np.float64)
    s_dim = cov.shape[0]
    cov_sym = 0.5 * (cov + cov.T)

    # Clip tiny negative numerical eigenvalues for strict PSD convexity
    eigs, vecs = np.linalg.eigh(cov_sym)
    eigs_psd = np.maximum(eigs, 0.0) + float(ridge_eps)
    q_mat = (vecs * eigs_psd[None, :]) @ vecs.T
    q_mat = 0.5 * (q_mat + q_mat.T)

    if allowed_mask is not None:
        mask = np.asarray(allowed_mask, dtype=bool)
        if not np.any(mask):
            mask = np.ones(s_dim, dtype=bool)
    else:
        mask = np.ones(s_dim, dtype=bool)

    active = np.where(mask)[0]
    k_act = len(active)
    if k_act == 1:
        w = np.zeros(s_dim, dtype=np.float64)
        w[active[0]] = 1.0
        return {"weights": w, "quad_val": float(w @ q_mat @ w)}

    q_sub = q_mat[np.ix_(active, active)]

    def obj(u: np.ndarray) -> float:
        return float(u @ q_sub @ u)

    def jac(u: np.ndarray) -> np.ndarray:
        return 2.0 * (q_sub @ u)

    constraints = [{"type": "eq", "fun": lambda u: float(np.sum(u) - 1.0), "jac": lambda u: np.ones(k_act)}]
    bounds = [(0.0, 1.0)] * k_act

    best_u = np.full(k_act, 1.0 / k_act, dtype=np.float64)
    best_val = obj(best_u)

    starts = [best_u] + [np.eye(k_act)[j] for j in range(k_act)]
    # Closed-form unconstrained min-var projection as warm start
    try:
        inv_ones = np.linalg.solve(q_sub, np.ones(k_act, dtype=np.float64))
        if np.sum(inv_ones) > 0:
            starts.append(project_to_simplex(inv_ones / np.sum(inv_ones)))
    except np.linalg.LinAlgError:
        pass

    for u0 in starts:
        res = minimize(
            obj,
            u0,
            method="SLSQP",
            jac=jac,
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-13, "maxiter": 500},
        )
        u_cand = project_to_simplex(res.x)
        v_cand = obj(u_cand)
        if v_cand < best_val:
            best_val = v_cand
            best_u = u_cand

    w_full = np.zeros(s_dim, dtype=np.float64)
    w_full[active] = best_u
    w_full = project_to_simplex(w_full)
    return {"weights": w_full, "quad_val": float(w_full @ q_mat @ w_full)}


def fit_f5_covariance_feasible(
    cal_est_norm_spr: np.ndarray,
    ridge_eps: float = 1.0e-8,
) -> Dict[str, object]:
    """Deployable covariance-aware fusion using Calibration replicate covariance (ZERO Oracle)."""
    cov_res = compute_error_covariance(cal_est_norm_spr, oracle_sp=None, scales_s=None)
    qp = solve_min_variance_simplex(cov_res.cov_cond, ridge_eps=ridge_eps)
    return {
        "weights": qp["weights"],
        "quad_val": qp["quad_val"],
        "sigma_used": cov_res.cov_cond,
        "is_oracle_assisted_upper_bound": False,
    }


def fit_f5_covariance_oracle_ub(
    cal_est_norm_spr: np.ndarray,
    cal_oracle_norm_sp: np.ndarray,
    ridge_eps: float = 1.0e-8,
    use_uncentered: bool = True,
) -> Dict[str, object]:
    """Oracle-assisted covariance upper bound strictly on Calibration split."""
    cov_res = compute_error_covariance(cal_est_norm_spr, oracle_sp=cal_oracle_norm_sp, scales_s=None)
    sigma = cov_res.cov_uncentered if use_uncentered else cov_res.cov_cond
    has_signal = np.max(np.abs(cal_oracle_norm_sp), axis=1) > 1e-10
    qp = solve_min_variance_simplex(sigma, ridge_eps=ridge_eps, allowed_mask=has_signal)
    return {
        "weights": qp["weights"],
        "quad_val": qp["quad_val"],
        "sigma_used": sigma,
        "mean_bias": cov_res.mean_bias,
        "has_signal": has_signal,
        "is_oracle_assisted_upper_bound": True,
    }


def fit_f5_covariance_bias_corrected(
    cal_est_norm_spr: np.ndarray,
    cal_est_half_norm_spr: Optional[np.ndarray] = None,
    ridge_eps: float = 1.0e-8,
) -> Dict[str, object]:
    """Deployable bias-corrected + covariance-aware fusion (Calibration subsampling bias shift + replicate Sigma_e)."""
    est = np.asarray(cal_est_norm_spr, dtype=np.float64)
    s_dim = est.shape[0]
    if cal_est_half_norm_spr is not None:
        est_half = np.asarray(cal_est_half_norm_spr, dtype=np.float64)
        # For O(1/n) bias B(n) = c/n: E[D_n] - E[D_{n/2}] = -c/n = -B(n) => B_hat(n) = mean(D_{n/2}) - mean(D_n)
        bias_shift = np.mean(est_half, axis=(1, 2)) - np.mean(est, axis=(1, 2))
    else:
        bias_shift = np.zeros(s_dim, dtype=np.float64)

    cov_res = compute_error_covariance(est, oracle_sp=None, scales_s=None)
    qp = solve_min_variance_simplex(cov_res.cov_cond, ridge_eps=ridge_eps)
    return {
        "weights": qp["weights"],
        "bias_shift": bias_shift,
        "quad_val": qp["quad_val"],
        "sigma_used": cov_res.cov_cond,
        "is_oracle_assisted_upper_bound": False,
    }
