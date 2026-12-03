"""Unbiased U-statistic Energy Distance estimator (beta=1, float64) with nested prefix evaluation.

Mathematical definition (Section 6.1):
    D_ES(P, Q) = E||X - Y|| - 0.5 E||X - X'|| - 0.5 E||Y - Y'||

Finite-sample unbiased U-statistic (for n >= 2, m >= 2):
    D_hat_ES = (1 / (n*m)) sum_{i,j} ||X_i - Y_j||
               - (1 / (2*n*(n-1))) sum_{i!=j} ||X_i - X_j||
               - (1 / (2*m*(m-1))) sum_{i!=j} ||Y_i - Y_j||

Important rules enforced:
  - Strict float64 precision.
  - n=1 cannot form an unbiased U-statistic; returns V-statistic explicitly flagged is_unbiased=False.
  - Significant negative U-statistic values are NEVER clipped away; only tiny numerical floor diagnostics
    are recorded separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class EnergyEstimatorOutput:
    """Finite-sample Energy Distance estimates across all nested sample sizes."""

    u_stat_by_n: Dict[int, np.ndarray]        # (P,) float64; for n=1 holds biased V-stat fallback
    v_stat_by_n: Dict[int, np.ndarray]        # (P,) float64 biased V-statistic benchmark for all n
    is_unbiased_by_n: Dict[int, bool]
    estimator_type_by_n: Dict[int, str]
    neg_fraction_by_n: Dict[int, float]
    min_val_by_n: Dict[int, float]


def energy_distance_u_stat_single(
    x: np.ndarray,
    y: np.ndarray,
    beta: float = 1.0,
) -> Tuple[float, bool]:
    """Exact single-pair float64 U-statistic (or V-statistic fallback if n < 2 or m < 2)."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if x64.ndim == 1:
        x64 = x64[None, :]
    if y64.ndim == 1:
        y64 = y64[None, :]
    n, m = x64.shape[0], y64.shape[0]

    d_xy = np.linalg.norm(x64[:, None, :] - y64[None, :, :], axis=-1)
    d_xx = np.linalg.norm(x64[:, None, :] - x64[None, :, :], axis=-1)
    d_yy = np.linalg.norm(y64[:, None, :] - y64[None, :, :], axis=-1)
    if beta != 1.0:
        d_xy = d_xy ** beta
        d_xx = d_xx ** beta
        d_yy = d_yy ** beta

    np.fill_diagonal(d_xx, 0.0)
    np.fill_diagonal(d_yy, 0.0)
    cross = float(np.sum(d_xy)) / float(n * m)
    if n < 2 or m < 2:
        # Biased V-statistic fallback (cannot construct unbiased U-stat at n=1)
        s_xx = float(np.sum(d_xx)) / float(n * n)
        s_yy = float(np.sum(d_yy)) / float(m * m)
        return cross - 0.5 * s_xx - 0.5 * s_yy, False

    s_xx = float(np.sum(d_xx)) / float(n * (n - 1))
    s_yy = float(np.sum(d_yy)) / float(m * (m - 1))
    return cross - 0.5 * s_xx - 0.5 * s_yy, True


def estimate_energy_nested_batch(
    y_p: torch.Tensor,
    y_q: torch.Tensor,
    sample_sizes: Sequence[int],
    beta: float = 1.0,
    batch_pairs: int = 100,
) -> EnergyEstimatorOutput:
    """Compute exact float64 U-stat and V-stat Energy Distance across ALL nested n in one batched pass.

    Computes pairwise Euclidean distance matrices once at n_max, then uses exact 2D prefix sums
    so every nested sample size n <= n_max is evaluated in O(1) additional work.
    """
    if not (0.0 < beta < 2.0):
        raise ValueError(f"beta must be in (0, 2), got {beta}")
    sizes = sorted(int(s) for s in sample_sizes)
    p_total, n_max, _ = y_p.shape
    if sizes[-1] > n_max or y_q.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_p={y_p.shape}, y_q={y_q.shape}, max_n={sizes[-1]}")

    u_out = {n: np.empty(p_total, dtype=np.float64) for n in sizes}
    v_out = {n: np.empty(p_total, dtype=np.float64) for n in sizes}

    diag_mask = torch.eye(n_max, dtype=torch.bool, device=y_p.device).unsqueeze(0)

    with torch.no_grad():
        for start in range(0, p_total, int(batch_pairs)):
            end = min(start + int(batch_pairs), p_total)
            xp = y_p[start:end].to(torch.float64)
            xq = y_q[start:end].to(torch.float64)

            # Fast float64 batched Euclidean distance via cuBLAS dgemm (x^2 + y^2 - 2 x y^T)
            xp2 = (xp * xp).sum(dim=2, keepdim=True)
            xq2 = (xq * xq).sum(dim=2, keepdim=True)
            d_pq = torch.sqrt(torch.clamp(xp2 + xq2.transpose(1, 2) - 2.0 * torch.bmm(xp, xq.transpose(1, 2)), min=0.0))
            d_pp = torch.sqrt(torch.clamp(xp2 + xp2.transpose(1, 2) - 2.0 * torch.bmm(xp, xp.transpose(1, 2)), min=0.0))
            d_qq = torch.sqrt(torch.clamp(xq2 + xq2.transpose(1, 2) - 2.0 * torch.bmm(xq, xq.transpose(1, 2)), min=0.0))

            if beta != 1.0:
                d_pq = d_pq.pow(beta)
                d_pp = d_pp.pow(beta)
                d_qq = d_qq.pow(beta)

            d_pp = d_pp.masked_fill(diag_mask, 0.0)
            d_qq = d_qq.masked_fill(diag_mask, 0.0)

            # 2D prefix sums: P[b, n-1, n-1] == sum_{0 <= i < n, 0 <= j < n} D[b, i, j]
            cs_pq = d_pq.cumsum(dim=1).cumsum(dim=2)
            cs_pp = d_pp.cumsum(dim=1).cumsum(dim=2)
            cs_qq = d_qq.cumsum(dim=1).cumsum(dim=2)

            for n in sizes:
                idx = n - 1
                sum_pq = cs_pq[:, idx, idx]
                sum_pp = cs_pp[:, idx, idx]
                sum_qq = cs_qq[:, idx, idx]

                nf = float(n)
                cross = sum_pq / (nf * nf)
                v_val = cross - 0.5 * (sum_pp / (nf * nf)) - 0.5 * (sum_qq / (nf * nf))
                v_out[n][start:end] = v_val.detach().cpu().numpy()

                if n >= 2:
                    denom = nf * (nf - 1.0)
                    u_val = cross - 0.5 * (sum_pp / denom) - 0.5 * (sum_qq / denom)
                    u_out[n][start:end] = u_val.detach().cpu().numpy()
                else:
                    # n == 1: biased V-statistic fallback (explicitly flagged is_unbiased=False)
                    u_out[n][start:end] = v_out[n][start:end]

    is_unbiased = {n: (n >= 2) for n in sizes}
    est_type = {n: ("u_statistic_unbiased" if n >= 2 else "v_statistic_biased") for n in sizes}
    neg_frac = {n: float(np.mean(u_out[n] < 0.0)) for n in sizes}
    min_val = {n: float(np.min(u_out[n])) for n in sizes}

    return EnergyEstimatorOutput(
        u_stat_by_n=u_out,
        v_stat_by_n=v_out,
        is_unbiased_by_n=is_unbiased,
        estimator_type_by_n=est_type,
        neg_fraction_by_n=neg_frac,
        min_val_by_n=min_val,
    )
