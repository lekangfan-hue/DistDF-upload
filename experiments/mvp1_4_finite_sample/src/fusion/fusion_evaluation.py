"""Unified fusion evaluation suite (Section 9 & 10) with strict train/cal/test separation."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from experiments.mvp1_4_finite_sample.src.analysis.bias_variance import (
    compute_bias_variance_metrics,
)
from experiments.mvp1_4_finite_sample.src.analysis.ranking_stability import (
    compute_ranking_stability_metrics,
)


def fit_training_scales(
    train_est_spr: np.ndarray,
    method: str = "train_pair_std",
    eps: float = 1.0e-8,
) -> np.ndarray:
    """Fit positive per-score normalization scales strictly on Training split finite-sample estimates.

    ZERO Test data and ZERO Oracle data enter this function.
    """
    est = np.asarray(train_est_spr, dtype=np.float64)  # (S, P_tr, R_tr)
    s_dim = est.shape[0]
    scales = np.empty(s_dim, dtype=np.float64)
    for s in range(s_dim):
        vals = est[s].reshape(-1)
        if method == "train_median_pos":
            pos = vals[vals > float(eps)]
            sc = float(np.median(pos)) if len(pos) > 0 else float(np.std(vals))
        else:
            # Default: total standard deviation across Training (pairs x replicates)
            sc = float(np.std(vals, ddof=1))
        scales[s] = max(sc, float(eps))
    return scales


def apply_fusion(
    est_norm_spr: np.ndarray,
    weights: np.ndarray,
    bias_shift: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute fused score tensor of shape (P, R) from normalized scores (S, P, R) and simplex weights (S,)."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if np.any(w < -1e-12) or abs(float(np.sum(w)) - 1.0) > 1e-9:
        raise ValueError(f"Fusion weights must lie on simplex, got {w} (sum={np.sum(w)})")
    est = np.asarray(est_norm_spr, dtype=np.float64)
    if bias_shift is not None:
        est = est - np.asarray(bias_shift, dtype=np.float64).reshape(-1, 1, 1)
    return np.tensordot(w, est, axes=([0], [0]))  # (P, R)


def evaluate_fused_predictions(
    fused_pr: np.ndarray,
    test_sw2_norm_p: np.ndarray,
    test_self_oracle_p: Optional[np.ndarray] = None,
    top_ks: Sequence[int] = (10, 30, 50),
    rrmse_eps: float = 1.0e-8,
) -> Dict[str, float]:
    """Evaluate fused finite-sample divergence estimates on Test split against Oracle SW2 & self-target."""
    bv_sw2 = compute_bias_variance_metrics(fused_pr, test_sw2_norm_p, rrmse_eps=rrmse_eps)
    rk_sw2 = compute_ranking_stability_metrics(fused_pr, test_sw2_norm_p, top_ks=top_ks)

    out: Dict[str, float] = {
        "sw2_rmse_global": bv_sw2["rmse_global"],
        "sw2_rrmse_global": bv_sw2["rrmse_global"],
        "sw2_rrmse_pair_median": bv_sw2["rrmse_pair_median_nz"],
        "sw2_bias_mean": bv_sw2["bias_mean"],
        "sw2_var_mean": bv_sw2["var_mean"],
        "sw2_spearman": rk_sw2["spearman_mean"],
        "sw2_spearman_std": rk_sw2["spearman_std"],
        "sw2_kendall": rk_sw2["kendall_mean"],
        "sw2_pairwise_acc": rk_sw2["pairwise_acc_mean"],
        "sw2_rep_consistency": rk_sw2["replicate_rank_consistency"],
    }
    for k in top_ks:
        ki = int(k)
        out[f"sw2_recall_at_{ki}"] = rk_sw2[f"recall_at_{ki}_mean"]

    if test_self_oracle_p is not None:
        bv_self = compute_bias_variance_metrics(fused_pr, test_self_oracle_p, rrmse_eps=rrmse_eps)
        out["self_target_rmse"] = bv_self["rmse_global"]
        out["self_target_rrmse"] = bv_self["rrmse_global"]
        out["self_target_bias"] = bv_self["bias_mean"]
        out["self_target_var"] = bv_self["var_mean"]

    return out
