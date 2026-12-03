"""F4: Reliability-Weighted Score Fusion (Feasible Calibration & Oracle-assisted Upper Bound).

Formula (Section 9 F4):
    lambda_s proportional to 1 / (Bias_hat_s^2 + Var_hat_s + eps)

Strictly separates:
  1. F4_reliability_feasible (Deployable, ZERO Oracle):
       - Var_hat_s: within-pair replicate variance on Calibration split (Oracle cancels identically!).
       - Bias_hat_s: feasible subsampling bias proxy (mean(D_hat_n) - mean(D_hat_{n/2})) on Calibration split
         (or 0 when n/2 is unavailable/biased n=1).
  2. F4_reliability_oracle_ub (Oracle-assisted Upper Bound):
       - Uses Calibration Oracle errors e_s = D_hat_s - D_s^Oracle to compute exact Calibration Bias^2 + Var.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from experiments.mvp1_4_finite_sample.src.fusion.equal_weight import project_to_simplex


def fit_f4_reliability_feasible(
    cal_est_norm_spr: np.ndarray,
    cal_est_half_norm_spr: Optional[np.ndarray] = None,
    eps: float = 1.0e-6,
) -> Dict[str, object]:
    """Fit deployable reliability weights strictly from Calibration replicate variance & subsampling bias."""
    est = np.asarray(cal_est_norm_spr, dtype=np.float64)  # (S, P_cal, R_cal)
    s_dim, _, r_dim = est.shape

    # Within-pair replicate variance (pure sampling variance, ZERO Oracle required)
    if r_dim > 1:
        var_s = np.mean(np.var(est, axis=2, ddof=1), axis=1)
    else:
        var_s = np.var(est[:, :, 0], axis=1)

    # Feasible Richardson/subsampling bias proxy on Calibration if n/2 >= 2 is available
    if cal_est_half_norm_spr is not None:
        est_half = np.asarray(cal_est_half_norm_spr, dtype=np.float64)
        # For O(1/n) bias: E[D_n] - E[D_{n/2}] ~ -b/n, so |mean_n - mean_{n/2}| estimates |bias_n|
        bias_proxy_s = np.mean(est, axis=(1, 2)) - np.mean(est_half, axis=(1, 2))
    else:
        bias_proxy_s = np.zeros(s_dim, dtype=np.float64)

    mse_proxy = bias_proxy_s ** 2 + np.maximum(var_s, 0.0) + float(eps)
    inv_err = 1.0 / mse_proxy
    w = project_to_simplex(inv_err / np.sum(inv_err))

    return {
        "weights": w,
        "var_hat": var_s,
        "bias_hat": bias_proxy_s,
        "mse_proxy": mse_proxy,
        "is_oracle_assisted_upper_bound": False,
    }


def fit_f4_reliability_oracle_ub(
    cal_est_norm_spr: np.ndarray,
    cal_oracle_norm_sp: np.ndarray,
    eps: float = 1.0e-6,
) -> Dict[str, object]:
    """Fit Oracle-assisted reliability upper bound strictly on Calibration split."""
    est = np.asarray(cal_est_norm_spr, dtype=np.float64)
    orc = np.asarray(cal_oracle_norm_sp, dtype=np.float64)
    s_dim = est.shape[0]

    # Detect zero-signal scores on Calibration (e.g., QS/TW in Scenario C where oracle == 0)
    orc_span = np.max(np.abs(orc), axis=1)
    has_signal = orc_span > 1e-10

    pair_mean = np.mean(est, axis=2)  # (S, P)
    bias_sp = pair_mean - orc
    bias_sq_s = np.mean(bias_sp ** 2, axis=1)
    var_s = np.mean(np.var(est, axis=2, ddof=1), axis=1) if est.shape[2] > 1 else np.zeros(s_dim)

    mse_s = bias_sq_s + np.maximum(var_s, 0.0) + float(eps)
    inv_err = np.where(has_signal, 1.0 / mse_s, 0.0)
    if np.sum(inv_err) <= 0.0:
        inv_err = 1.0 / mse_s
    w = project_to_simplex(inv_err / np.sum(inv_err))

    return {
        "weights": w,
        "var_hat": var_s,
        "bias_sq_hat": bias_sq_s,
        "has_signal": has_signal,
        "is_oracle_assisted_upper_bound": True,
    }
