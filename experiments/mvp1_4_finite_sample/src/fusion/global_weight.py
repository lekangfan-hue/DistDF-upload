"""F3: Global Calibration/Validation Simplex Weighting (Oracle-assisted Upper Bound)."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.optimize import minimize

from experiments.mvp1_4_finite_sample.src.fusion.equal_weight import project_to_simplex


def fit_f3_global_oracle_weights(
    cal_est_norm_spr: np.ndarray,
    cal_target_norm_p: np.ndarray,
) -> Dict[str, object]:
    """Fit global simplex weights lambda in Delta minimizing Calibration MSE against Oracle SW2.

    METHODOLOGICAL DISCLOSURE (Section 9 F3):
        Because this optimizes against Calibration Oracle SW2 targets, it is explicitly labeled
        an Oracle-assisted calibration upper bound and MUST NOT be described as a deployable method.
        Test split NEVER enters this optimization.

    Args:
        cal_est_norm_spr: (S, P_cal, R_cal) Training-normalized Calibration finite-sample estimates.
        cal_target_norm_p: (P_cal,) Training-normalized Calibration Oracle SW2 target.
    """
    est = np.asarray(cal_est_norm_spr, dtype=np.float64)
    tgt = np.asarray(cal_target_norm_p, dtype=np.float64)
    s_dim, p_dim, r_dim = est.shape

    # Flatten (P_cal, R_cal) to (N_obs, S)
    x = np.transpose(est, (1, 2, 0)).reshape(p_dim * r_dim, s_dim)
    y = np.repeat(tgt, r_dim)
    n_obs = float(len(y))

    # Quadratic form: (1/N) ||X w - y||^2
    xtx = (x.T @ x) / n_obs
    xty = (x.T @ y) / n_obs
    yty = float(np.dot(y, y)) / n_obs

    def obj(w: np.ndarray) -> float:
        return float(w @ xtx @ w - 2.0 * np.dot(w, xty) + yty)

    def jac(w: np.ndarray) -> np.ndarray:
        return 2.0 * (xtx @ w - xty)

    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(s_dim)}]
    bounds = [(0.0, 1.0)] * s_dim

    best_w = np.full(s_dim, 1.0 / s_dim, dtype=np.float64)
    best_val = obj(best_w)

    starts = [best_w] + [np.eye(s_dim)[k] for k in range(s_dim)]
    for w0 in starts:
        res = minimize(
            obj,
            w0,
            method="SLSQP",
            jac=jac,
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        w_cand = project_to_simplex(res.x)
        val_cand = obj(w_cand)
        if val_cand < best_val:
            best_val = val_cand
            best_w = w_cand

    return {
        "weights": best_w,
        "cal_mse": float(best_val),
        "is_oracle_assisted_upper_bound": True,
    }
