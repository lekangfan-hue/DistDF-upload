"""Finite-sample bias, variance, RMSE, and relative RMSE analysis (Section 7.1-7.4)."""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_bias_variance_metrics(
    est_pr: np.ndarray,
    oracle_p: np.ndarray,
    rrmse_eps: float = 1.0e-8,
    zero_oracle_threshold: float = 1.0e-8,
) -> Dict[str, float]:
    """Compute pair-level and aggregate Bias, Variance, RMSE, and RRMSE for one (scenario, seed, score, n).

    Args:
        est_pr: (P, R) float64 finite-sample estimates across P pairs and R independent replicates.
        oracle_p: (P,) float64 high-precision Oracle reference divergences.
    """
    est = np.asarray(est_pr, dtype=np.float64)
    orc = np.asarray(oracle_p, dtype=np.float64)
    if est.ndim != 2 or est.shape[0] != len(orc):
        raise ValueError(f"Shape mismatch: est={est.shape}, oracle={orc.shape}")

    err = est - orc[:, None]  # (P, R)
    mean_est_p = np.mean(est, axis=1)
    bias_p = mean_est_p - orc  # (P,)
    var_p_ddof0 = np.var(est, axis=1, ddof=0)
    var_p_unbiased = np.var(est, axis=1, ddof=1) if est.shape[1] > 1 else np.zeros_like(bias_p)
    mse_p = np.mean(err ** 2, axis=1)
    # Exact identity check: mse_p == bias_p^2 + var_p_ddof0
    rmse_p = np.sqrt(np.maximum(mse_p, 0.0))
    mae_p = np.mean(np.abs(err), axis=1)

    nonzero_mask = np.abs(orc) > float(zero_oracle_threshold)
    n_nonzero = int(np.sum(nonzero_mask))
    n_zero = int(len(orc) - n_nonzero)

    # Aggregate global RMSE and global RRMSE
    global_mse = float(np.mean(mse_p))
    global_rmse = float(np.sqrt(max(global_mse, 0.0)))
    global_bias = float(np.mean(bias_p))
    global_abs_bias = float(np.mean(np.abs(bias_p)))
    global_var = float(np.mean(var_p_unbiased))
    mean_abs_orc = float(np.mean(np.abs(orc)))

    if n_nonzero > 0:
        rrmse_per_pair_nz = rmse_p[nonzero_mask] / (np.abs(orc[nonzero_mask]) + float(rrmse_eps))
        rrmse_pair_mean_nz = float(np.mean(rrmse_per_pair_nz))
        rrmse_pair_median_nz = float(np.median(rrmse_per_pair_nz))
        global_rrmse = float(global_rmse / (mean_abs_orc + float(rrmse_eps)))
    else:
        # True divergence is identically ~0 (e.g. QS/TW in Scenario C); RRMSE is undefined
        rrmse_pair_mean_nz = float("nan")
        rrmse_pair_median_nz = float("nan")
        global_rrmse = float("nan")

    zero_abs_err = float(np.mean(mae_p[~nonzero_mask])) if n_zero > 0 else float("nan")

    return {
        "n_pairs": int(len(orc)),
        "n_replicates": int(est.shape[1]),
        "n_nonzero_oracle": n_nonzero,
        "n_zero_oracle": n_zero,
        "oracle_mean": float(np.mean(orc)),
        "oracle_median": float(np.median(orc)),
        "est_mean": float(np.mean(est)),
        "bias_mean": global_bias,
        "abs_bias_mean": global_abs_bias,
        "bias_sq_mean": float(np.mean(bias_p ** 2)),
        "var_mean": global_var,
        "std_mean": float(np.sqrt(max(global_var, 0.0))),
        "rmse_global": global_rmse,
        "rmse_pair_mean": float(np.mean(rmse_p)),
        "mae_global": float(np.mean(mae_p)),
        "rrmse_global": global_rrmse,
        "rrmse_pair_mean_nz": rrmse_pair_mean_nz,
        "rrmse_pair_median_nz": rrmse_pair_median_nz,
        "zero_oracle_mae": zero_abs_err,
        "neg_fraction": float(np.mean(est < 0.0)),
        "min_est": float(np.min(est)),
        "q05_est": float(np.quantile(est, 0.05)),
    }
