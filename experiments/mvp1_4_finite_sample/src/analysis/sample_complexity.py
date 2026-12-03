"""Sample complexity curve fitting and threshold analysis (Section 7.6)."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def estimate_sample_complexity(
    sample_sizes: Sequence[int],
    rrmse_values: Sequence[float],
    spearman_values: Sequence[float],
    rmse_values: Sequence[float],
    rrmse_threshold: float = 0.10,
    spearman_threshold: float = 0.90,
) -> Dict[str, float | bool | str]:
    """Compute log-log convergence slope and minimum sample sizes reaching engineering thresholds.

    Evaluates strictly on n >= 2 (unbiased / cross-fitted regime) while retaining full curve values.
    """
    ns = np.asarray(sample_sizes, dtype=np.float64)
    rrmse = np.asarray(rrmse_values, dtype=np.float64)
    sp = np.asarray(spearman_values, dtype=np.float64)
    rmse = np.asarray(rmse_values, dtype=np.float64)

    mask_unb = ns >= 2.0
    ns_u = ns[mask_unb]
    rrmse_u = rrmse[mask_unb]
    sp_u = sp[mask_unb]
    rmse_u = rmse[mask_unb]

    # Log-log convergence rate: RMSE_n ~ c * n^(-alpha)
    valid_rmse = np.isfinite(rmse_u) & (rmse_u > 1e-15)
    if np.sum(valid_rmse) >= 2:
        x_log = np.log(ns_u[valid_rmse])
        y_log = np.log(rmse_u[valid_rmse])
        slope, intercept = np.polyfit(x_log, y_log, 1)
        rmse_rate_alpha = float(-slope)
        y_hat = slope * x_log + intercept
        ss_res = float(np.sum((y_log - y_hat) ** 2))
        ss_tot = float(np.sum((y_log - np.mean(y_log)) ** 2))
        loglog_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 1.0
    else:
        rmse_rate_alpha = float("nan")
        loglog_r2 = float("nan")

    # Minimum grid n achieving RRMSE <= rrmse_threshold
    n_rrmse_grid = float("nan")
    n_rrmse_interp = float("nan")
    reached_rrmse = False
    valid_r = np.isfinite(rrmse_u)
    if np.any(valid_r):
        nv = ns_u[valid_r]
        rv = rrmse_u[valid_r]
        hit = np.where(rv <= float(rrmse_threshold))[0]
        if len(hit) > 0:
            idx = int(hit[0])
            reached_rrmse = True
            n_rrmse_grid = float(nv[idx])
            if idx == 0:
                n_rrmse_interp = float(nv[0])
            else:
                # Log-log interpolation between idx-1 and idx
                r0, r1 = max(rv[idx - 1], 1e-15), max(rv[idx], 1e-15)
                if r0 > rrmse_threshold >= r1:
                    frac = (np.log(r0) - np.log(rrmse_threshold)) / max(np.log(r0) - np.log(r1), 1e-15)
                    n_rrmse_interp = float(np.exp(np.log(nv[idx - 1]) + frac * (np.log(nv[idx]) - np.log(nv[idx - 1]))))
                else:
                    n_rrmse_interp = float(nv[idx])

    # Minimum grid n achieving Spearman >= spearman_threshold
    n_sp_grid = float("nan")
    n_sp_interp = float("nan")
    reached_sp = False
    valid_s = np.isfinite(sp_u)
    if np.any(valid_s):
        nv = ns_u[valid_s]
        sv = sp_u[valid_s]
        hit = np.where(sv >= float(spearman_threshold))[0]
        if len(hit) > 0:
            idx = int(hit[0])
            reached_sp = True
            n_sp_grid = float(nv[idx])
            if idx == 0:
                n_sp_interp = float(nv[0])
            else:
                s0, s1 = sv[idx - 1], sv[idx]
                if s0 < spearman_threshold <= s1:
                    frac = (spearman_threshold - s0) / max(s1 - s0, 1e-15)
                    n_sp_interp = float(np.exp(np.log(nv[idx - 1]) + frac * (np.log(nv[idx]) - np.log(nv[idx - 1]))))
                else:
                    n_sp_interp = float(nv[idx])

    return {
        "rmse_convergence_alpha": rmse_rate_alpha,
        "rmse_loglog_r2": loglog_r2,
        "reached_rrmse_thresh": reached_rrmse,
        "n_required_rrmse_grid": n_rrmse_grid,
        "n_required_rrmse_interp": n_rrmse_interp,
        "rrmse_at_n256": float(rrmse_u[-1]) if len(rrmse_u) > 0 else float("nan"),
        "reached_spearman_thresh": reached_sp,
        "n_required_spearman_grid": n_sp_grid,
        "n_required_spearman_interp": n_sp_interp,
        "spearman_at_n256": float(sp_u[-1]) if len(sp_u) > 0 else float("nan"),
    }
