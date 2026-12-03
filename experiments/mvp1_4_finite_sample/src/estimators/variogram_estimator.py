"""Unbiased variance-corrected Variogram Score divergence estimator (p=1, float64).

Mathematical definition (Section 6.2):
    g_{ab}(Y) = |Y_a - Y_b|^p
    D_VS(P, Q) = sum_{(a,b)} w_{ab} (m_{P,ab} - m_{Q,ab})^2

Unbiased finite-sample estimator (for n >= 2, m >= 2):
    D_hat_VS = sum_{(a,b)} w_{ab} [ (g_bar_P - g_bar_Q)^2 - s_P^2 / n - s_Q^2 / m ]

where s_P^2 and s_Q^2 are exact unbiased sample variances (ddof=1).
Uses shifted prefix sums (g - g_0) to prevent catastrophic floating-point cancellation.
n=1 falls back to biased V-statistic explicitly tagged is_unbiased=False.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import (
    VariogramPairSpec,
)


@dataclass
class VariogramEstimatorOutput:
    """Finite-sample Variogram Score divergence estimates across nested n, lags, and cross-var."""

    u_stat_by_n: Dict[int, np.ndarray]                # (P,) primary temporal unbiased (n>=2) or V-stat (n=1)
    v_stat_by_n: Dict[int, np.ndarray]                # (P,) biased plug-in V-stat for all n
    per_lag_by_n: Dict[int, Dict[str, np.ndarray]]    # per lag group unbiased breakdown
    cross_var_by_n: Optional[Dict[int, np.ndarray]]   # auxiliary with cross-variable pairs
    is_unbiased_by_n: Dict[int, bool]
    estimator_type_by_n: Dict[int, str]
    neg_fraction_by_n: Dict[int, float]
    min_val_by_n: Dict[int, float]


def variogram_divergence_unbiased_single(
    x: np.ndarray,
    y: np.ndarray,
    pair_spec: VariogramPairSpec,
    p: float = 1.0,
) -> Tuple[float, bool]:
    """Exact single-pair float64 unbiased Variogram divergence (or V-stat if n<2 or m<2)."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if x64.ndim == 1:
        x64 = x64[None, :]
    if y64.ndim == 1:
        y64 = y64[None, :]
    n, m = x64.shape[0], y64.shape[0]

    gp = np.abs(x64[:, pair_spec.idx_a] - x64[:, pair_spec.idx_b]) ** float(p)
    gq = np.abs(y64[:, pair_spec.idx_a] - y64[:, pair_spec.idx_b]) ** float(p)
    mp = np.mean(gp, axis=0)
    mq = np.mean(gq, axis=0)
    sq_diff = (mp - mq) ** 2
    if n < 2 or m < 2:
        return float(np.sum(pair_spec.weights * sq_diff)), False
    sp2 = np.var(gp, axis=0, ddof=1)
    sq2 = np.var(gq, axis=0, ddof=1)
    unbiased_terms = sq_diff - sp2 / float(n) - sq2 / float(m)
    return float(np.sum(pair_spec.weights * unbiased_terms)), True


def _eval_vs_spec_nested(
    y_p: torch.Tensor,
    y_q: torch.Tensor,
    pair_spec: VariogramPairSpec,
    sizes: Sequence[int],
    p: float = 1.0,
    batch_pairs: int = 100,
    compute_groups: bool = False,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, Dict[str, np.ndarray]]]:
    p_total = int(y_p.shape[0])
    dev = y_p.device
    ia = torch.as_tensor(pair_spec.idx_a, dtype=torch.long, device=dev)
    ib = torch.as_tensor(pair_spec.idx_b, dtype=torch.long, device=dev)
    w_t = torch.as_tensor(pair_spec.weights, dtype=torch.float64, device=dev)

    grp_weights_t: Dict[str, torch.Tensor] = {}
    if compute_groups:
        for gname, mask in pair_spec.group_masks.items():
            wg = np.zeros_like(pair_spec.weights)
            wg[mask] = pair_spec.weights[mask]
            wg = wg / np.sum(wg)
            grp_weights_t[gname] = torch.as_tensor(wg, dtype=torch.float64, device=dev)

    u_out = {n: np.empty(p_total, dtype=np.float64) for n in sizes}
    v_out = {n: np.empty(p_total, dtype=np.float64) for n in sizes}
    grp_out: Dict[int, Dict[str, np.ndarray]] = (
        {n: {g: np.empty(p_total, dtype=np.float64) for g in grp_weights_t} for n in sizes}
        if compute_groups
        else {}
    )

    with torch.no_grad():
        for start in range(0, p_total, int(batch_pairs)):
            end = min(start + int(batch_pairs), p_total)
            xp = y_p[start:end].to(torch.float64)  # (B, n_max, D_Y)
            xq = y_q[start:end].to(torch.float64)

            gp = torch.abs(xp[:, :, ia] - xp[:, :, ib])  # (B, n_max, N_vs)
            gq = torch.abs(xq[:, :, ia] - xq[:, :, ib])
            if p != 1.0:
                gp = gp.pow(float(p))
                gq = gq.pow(float(p))

            # Shift by first observation per pair/coord for numerically exact variance prefix sums
            gp0 = gp[:, :1, :]
            gq0 = gq[:, :1, :]
            dp = gp - gp0
            dq = gq - gq0

            cs_dp = dp.cumsum(dim=1)
            cs_dp2 = (dp * dp).cumsum(dim=1)
            cs_dq = dq.cumsum(dim=1)
            cs_dq2 = (dq * dq).cumsum(dim=1)

            for n in sizes:
                idx = n - 1
                nf = float(n)
                sum_dp = cs_dp[:, idx, :]
                sum_dq = cs_dq[:, idx, :]
                mean_p = gp0[:, 0, :] + sum_dp / nf
                mean_q = gq0[:, 0, :] + sum_dq / nf
                sq_diff = (mean_p - mean_q) ** 2  # (B, N_vs)

                v_vals = (sq_diff @ w_t).detach().cpu().numpy()
                v_out[n][start:end] = v_vals

                if n >= 2:
                    var_p = torch.clamp(cs_dp2[:, idx, :] - (sum_dp * sum_dp) / nf, min=0.0) / (nf - 1.0)
                    var_q = torch.clamp(cs_dq2[:, idx, :] - (sum_dq * sum_dq) / nf, min=0.0) / (nf - 1.0)
                    terms = sq_diff - var_p / nf - var_q / nf
                else:
                    terms = sq_diff

                u_out[n][start:end] = (terms @ w_t).detach().cpu().numpy()
                if compute_groups:
                    for gname, wgt in grp_weights_t.items():
                        grp_out[n][gname][start:end] = (terms @ wgt).detach().cpu().numpy()

    return u_out, v_out, grp_out


def estimate_variogram_nested_batch(
    y_p: torch.Tensor,
    y_q: torch.Tensor,
    sample_sizes: Sequence[int],
    pair_spec_primary: VariogramPairSpec,
    pair_spec_with_cross: Optional[VariogramPairSpec] = None,
    p: float = 1.0,
    batch_pairs: int = 100,
    report_per_lag: bool = True,
) -> VariogramEstimatorOutput:
    """Compute exact float64 unbiased VS divergence across all nested sample sizes."""
    sizes = sorted(int(s) for s in sample_sizes)
    u_out, v_out, grp_out = _eval_vs_spec_nested(
        y_p, y_q, pair_spec_primary, sizes, p=p, batch_pairs=batch_pairs, compute_groups=report_per_lag
    )

    cross_out: Optional[Dict[int, np.ndarray]] = None
    if pair_spec_with_cross is not None:
        cross_out, _, _ = _eval_vs_spec_nested(
            y_p, y_q, pair_spec_with_cross, sizes, p=p, batch_pairs=batch_pairs, compute_groups=False
        )

    is_unbiased = {n: (n >= 2) for n in sizes}
    est_type = {n: ("unbiased_var_corrected" if n >= 2 else "v_statistic_biased") for n in sizes}
    neg_frac = {n: float(np.mean(u_out[n] < 0.0)) for n in sizes}
    min_val = {n: float(np.min(u_out[n])) for n in sizes}

    return VariogramEstimatorOutput(
        u_stat_by_n=u_out,
        v_stat_by_n=v_out,
        per_lag_by_n=grp_out,
        cross_var_by_n=cross_out,
        is_unbiased_by_n=is_unbiased,
        estimator_type_by_n=est_type,
        neg_fraction_by_n=neg_frac,
        min_val_by_n=min_val,
    )
