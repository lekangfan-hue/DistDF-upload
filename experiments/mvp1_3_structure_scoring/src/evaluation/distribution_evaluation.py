"""Comprehensive local conditional distribution evaluation against Analytic Posterior Oracle.

Evaluates:
  1. Zero-MC-noise Local Analytic SW2
  2. Local Variogram Score discrepancy against exact analytical posterior moments + single-obs VS
  3. Local Tail-weighted CRPS excess against exact analytical posterior (total/lower/upper) + single-obs TWCRPS
  4. Downstream predictive interval diagnostics (tail quantile errors @ 0.90/0.95/0.99,
     90%/95% coverage & width, and extreme-event probability error).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch

from experiments.mvp1_3_structure_scoring.src.oracle.oracle_sliced_wasserstein import (
    compute_local_distribution_analytic_sw2,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior_cdf import (
    MarginalScenarioParams,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior_quantile import (
    invert_marginal_mixture_quantiles,
)
from experiments.mvp1_3_structure_scoring.src.scoring.quantile_score import (
    pinball_loss,
)
from experiments.mvp1_3_structure_scoring.src.scoring.tail_weighted_crps import (
    TWCRPSQuadrature,
    empirical_local_twcrps_divergence,
)
from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import (
    VariogramPairSpec,
    empirical_variogram_moments,
)


def _weighted_empirical_quantiles_3d(
    weights: np.ndarray,
    ref_futures_2d: np.ndarray,
    probs: np.ndarray,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Compute weighted empirical quantiles of shape (N_q, D_Y, len(probs)) using vectorized torch.searchsorted."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_q, n_r = weights.shape
    d_y = ref_futures_2d.shape[1]
    l_p = len(probs)
    w_t = torch.as_tensor(weights, dtype=torch.float64, device=dev)
    rf_t = torch.as_tensor(ref_futures_2d, dtype=torch.float64, device=dev)
    p_t = torch.as_tensor(probs, dtype=torch.float64, device=dev).unsqueeze(0).expand(n_q, l_p).contiguous()
    out_t = torch.empty((n_q, d_y, l_p), dtype=torch.float64, device=dev)
    for d in range(d_y):
        s_vals, order = torch.sort(rf_t[:, d], stable=True)
        cdf = torch.cumsum(w_t[:, order], dim=1)
        cdf[:, -1] = 1.0
        idx = torch.searchsorted(cdf, p_t, right=False).clamp(0, n_r - 1)
        out_t[:, d, :] = s_vals[idx]
    return out_t.cpu().numpy()


def evaluate_local_distribution_suite(
    weights: np.ndarray,
    ref_futures: np.ndarray,
    test_futures: np.ndarray,
    true_posteriors: np.ndarray,
    true_proj_quantiles_nml: np.ndarray,
    projections: np.ndarray,
    u_grid: np.ndarray,
    generator,
    vs_pairs: VariogramPairSpec,
    vs_comp_moments: np.ndarray,
    tw_quad: TWCRPSQuadrature,
    marg_params: MarginalScenarioParams,
    device: torch.device,
    compute_downstream_intervals: bool = True,
) -> Dict[str, np.ndarray]:
    """Compute full suite of per-query local distribution accuracy metrics."""
    w = np.asarray(weights, dtype=np.float64)
    rf2d = np.asarray(ref_futures, dtype=np.float64).reshape(ref_futures.shape[0], -1)
    tf2d = np.asarray(test_futures, dtype=np.float64).reshape(test_futures.shape[0], -1)
    q_true = np.asarray(true_posteriors, dtype=np.float64)

    # 1. Local Analytic SW2 (exact against analytic posterior quantiles)
    local_sw2 = compute_local_distribution_analytic_sw2(
        weights=w,
        ref_futures=ref_futures,
        true_quantiles_nml=true_proj_quantiles_nml,
        projections=projections,
        u_grid=u_grid,
        device=device,
    )

    # 2. Local Variogram discrepancy against exact analytic posterior moments:
    #    D_VS(P_hat_i, P_true_i) = sum w_{ab} (m_{hat_i, ab} - m_{true_i, ab})^2
    m_hat = empirical_variogram_moments(w, ref_futures, vs_pairs, p=1.0)  # (N_q, N_pairs)
    m_true = q_true @ vs_comp_moments  # (N_q, N_pairs)
    local_vs_div = np.sum(vs_pairs.weights[None, :] * ((m_hat - m_true) ** 2), axis=1)

    # Single-observation proper Variogram Score on realized test Y_i (clearly distinguished!)
    obs_diff = np.abs(tf2d[:, vs_pairs.idx_a] - tf2d[:, vs_pairs.idx_b])
    obs_vs_score = np.sum(vs_pairs.weights[None, :] * ((obs_diff - m_hat) ** 2), axis=1)

    # 3. Local TWCRPS excess against exact analytic posterior (total, lower, upper)
    tw_dict = empirical_local_twcrps_divergence(
        weights=w,
        ref_futures=ref_futures,
        true_posteriors=q_true,
        generator=generator,
        quad=tw_quad,
        marg_params=marg_params,
        device=device,
    )

    res: Dict[str, np.ndarray] = {
        "local_sw2": local_sw2,
        "local_variogram_score": local_vs_div,
        "obs_variogram_score": obs_vs_score,
        "local_tail_crps": tw_dict["local_twcrps_excess"],
        "local_tail_crps_lower": tw_dict["local_twcrps_lower_excess"],
        "local_tail_crps_upper": tw_dict["local_twcrps_upper_excess"],
    }

    if compute_downstream_intervals:
        # 4. Downstream predictive intervals & tail quantile error + single-obs TWCRPS
        probs = np.array([0.025, 0.05, 0.90, 0.95, 0.975, 0.99], dtype=np.float64)
        emp_q = _weighted_empirical_quantiles_3d(w, rf2d, probs, device=device)  # (N_q, D_Y, 6)
        inv_true = invert_marginal_mixture_quantiles(q_true, marg_params, probs)
        true_q = inv_true.quantiles  # (N_q, 1 or D_Y, 6)
        if true_q.shape[1] == 1:
            true_q = np.broadcast_to(true_q, emp_q.shape)

        res["tail_q90_err"] = np.mean(np.abs(emp_q[:, :, 2] - true_q[:, :, 2]), axis=1)
        res["tail_q95_err"] = np.mean(np.abs(emp_q[:, :, 3] - true_q[:, :, 3]), axis=1)
        res["tail_q99_err"] = np.mean(np.abs(emp_q[:, :, 5] - true_q[:, :, 5]), axis=1)

        # 90% PI: [0.05, 0.95]; 95% PI: [0.025, 0.975]
        lo90, hi90 = emp_q[:, :, 1], emp_q[:, :, 3]
        lo95, hi95 = emp_q[:, :, 0], emp_q[:, :, 4]
        res["coverage_90"] = np.mean((tf2d >= lo90) & (tf2d <= hi90), axis=1)
        res["coverage_95"] = np.mean((tf2d >= lo95) & (tf2d <= hi95), axis=1)
        res["width_90"] = np.mean(hi90 - lo90, axis=1)
        res["width_95"] = np.mean(hi95 - lo95, axis=1)

        # Extreme-event probability error: |P_hat(Y_d > q_{0.95,true}) - 0.05|
        thr95 = true_q[:, :, 3]  # (N_q, D_Y)
        p_hat_ext = np.empty(w.shape[0], dtype=np.float64)
        for i in range(w.shape[0]):
            # Weighted fraction of ref_futures exceeding true 95th percentile, averaged over D_Y
            exceed = (rf2d > thr95[i][None, :]).astype(np.float64)  # (N_r, D_Y)
            p_hat_ext[i] = float(np.mean(np.abs(w[i] @ exceed - 0.05)))
        res["extreme_event_prob_err"] = p_hat_ext

        # Single-observation proper TWCRPS on realized test Y_i
        emp_q_tw = _weighted_empirical_quantiles_3d(w, rf2d, tw_quad.taus, device=device)
        pl = pinball_loss(tf2d[:, :, None], emp_q_tw, tw_quad.taus[None, None, :])
        res["obs_tail_crps"] = np.mean(np.tensordot(pl, tw_quad.int_weights, axes=([2], [0])), axis=1)

    return res
