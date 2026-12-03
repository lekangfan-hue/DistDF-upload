"""Strict K-fold cross-fitting engine for empirical quantile & TWCRPS proper-score divergences.

Eliminates in-sample quantile optimism bias:
  - Partition {0, ..., n-1} into K strictly disjoint folds I_1, ..., I_K.
  - For each fold k: fit empirical quantiles F_hat_{P, -k}^{-1}(tau) strictly on I_{-k}
    and evaluate BOTH cross-scores and self-scores strictly on the held-out fold I_k:
        S_PQ^(k) = mean_{y in Y_{Q, I_k}} rho_tau(y - q_{P, -k})
        S_QQ^(k) = mean_{y in Y_{Q, I_k}} rho_tau(y - q_{Q, -k})
        S_QP^(k) = mean_{y in Y_{P, I_k}} rho_tau(y - q_{Q, -k})
        S_PP^(k) = mean_{y in Y_{P, I_k}} rho_tau(y - q_{P, -k})
        D_hat_tau = (1 / (2K)) sum_{k=1}^K [ (S_PQ^(k) - S_QQ^(k)) + (S_QP^(k) - S_PP^(k)) ]
  - Exact property: when P == Q, E[D_hat_tau] == 0 identically for EVERY finite n >= 2!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


DEFAULT_FOLDS_BY_N: Dict[int, int] = {
    2: 2,
    4: 2,
    8: 4,
    16: 8,
    32: 8,
    64: 8,
    128: 8,
    256: 8,
}


@dataclass
class CrossFitFoldSpec:
    """Explicit train/eval index lists for K-fold cross-fitting."""

    n: int
    n_folds: int
    fit_size_min: int
    folds: List[Tuple[np.ndarray, np.ndarray]]  # list of (fit_idx, eval_idx)


def resolve_n_folds(n: int, folds_by_n: Optional[Dict[int, int]] = None) -> int:
    """Resolve K for sample size n >= 2."""
    n_i = int(n)
    if n_i < 2:
        return 0
    if folds_by_n is not None:
        if n_i in folds_by_n:
            k = int(folds_by_n[n_i])
        elif str(n_i) in folds_by_n:
            k = int(folds_by_n[str(n_i)])
        else:
            k = min(8, n_i)
    else:
        k = DEFAULT_FOLDS_BY_N.get(n_i, min(8, n_i))
    return max(2, min(k, n_i))


def build_kfold_splits(n: int, n_folds: int) -> CrossFitFoldSpec:
    """Build deterministic disjoint K-fold splits on {0, ..., n-1} with zero train/eval overlap."""
    n_i = int(n)
    k_i = int(n_folds)
    if n_i < 2 or k_i < 2 or k_i > n_i:
        raise ValueError(f"Invalid K-fold parameters: n={n_i}, n_folds={k_i}")
    all_idx = np.arange(n_i, dtype=np.int64)
    chunks = np.array_split(all_idx, k_i)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    fit_sizes: List[int] = []
    for k in range(k_i):
        eval_idx = chunks[k].astype(np.int64)
        mask = np.ones(n_i, dtype=bool)
        mask[eval_idx] = False
        fit_idx = all_idx[mask].astype(np.int64)
        # Strict anti-overlap check
        if np.intersect1d(fit_idx, eval_idx).size != 0:
            raise RuntimeError("Cross-fitting fold overlap detected!")
        folds.append((fit_idx, eval_idx))
        fit_sizes.append(len(fit_idx))
    return CrossFitFoldSpec(n=n_i, n_folds=k_i, fit_size_min=min(fit_sizes), folds=folds)


def empirical_quantiles_linear_torch(
    samples_bnd: torch.Tensor,
    taus_t: torch.Tensor,
) -> torch.Tensor:
    """Fast exact linear-interpolation quantiles along dim=1 (matches np.quantile(..., method='linear')).

    Args:
        samples_bnd: (B, n_fit, D_Y) float64
        taus_t:      (L,) float64 in (0, 1)

    Returns:
        quantiles of shape (B, L, D_Y) float64.
    """
    n_fit = int(samples_bnd.shape[1])
    sorted_vals, _ = torch.sort(samples_bnd, dim=1)  # (B, n_fit, D_Y)
    if n_fit == 1:
        return sorted_vals.expand(-1, int(taus_t.shape[0]), -1)

    pos = taus_t * float(n_fit - 1)  # (L,)
    lo = torch.floor(pos).to(torch.long)
    hi = torch.clamp(lo + 1, max=n_fit - 1)
    frac = (pos - lo.to(torch.float64)).view(1, -1, 1)  # (1, L, 1)

    q_lo = sorted_vals.index_select(1, lo)  # (B, L, D_Y)
    q_hi = sorted_vals.index_select(1, hi)  # (B, L, D_Y)
    return q_lo + frac * (q_hi - q_lo)


def _mean_pinball_batch(
    y_eval_sorted_bdm: torch.Tensor,
    y_eval_prefix_bdm1: torch.Tensor,
    y_eval_sum_bd: torch.Tensor,
    q_fit_bdl: torch.Tensor,
    taus_11l: torch.Tensor,
) -> torch.Tensor:
    """Exact O((B*D_Y)*(L log m)) float64 coordinate- & sample-averaged pinball loss.

    Exact algebraic identity for sorted y_(1) <= ... <= y_(m) with prefix sums S_k = sum_{j<=k} y_(j):
        (1/m) sum_{i=1}^m rho_tau(y_i - q) = (1/m) * [ tau * S_m - S_k + (k - m * tau) * q ]
    where k = #{i : y_i < q} == searchsorted(y_sorted, q, right=False).

    Avoids O(B * m * L * D_Y) 4D tensor allocation while matching direct evaluation to < 1e-14.

    Args:
        y_eval_sorted_bdm:  (B, D_Y, m) sorted float64
        y_eval_prefix_bdm1: (B, D_Y, m + 1) float64 with prefix[..., 0] == 0
        y_eval_sum_bd:      (B, D_Y) float64 total sum S_m
        q_fit_bdl:          (B, D_Y, L) float64
        taus_11l:           (1, 1, L) float64
    Returns:
        (B, L) float64 mean pinball loss across m samples and D_Y coordinates.
    """
    m = float(y_eval_sorted_bdm.shape[2])
    k_idx = torch.searchsorted(y_eval_sorted_bdm, q_fit_bdl, right=False)  # (B, D_Y, L) int64 in [0, m]
    s_k = torch.gather(y_eval_prefix_bdm1, dim=2, index=k_idx)             # (B, D_Y, L)
    k_f = k_idx.to(torch.float64)
    total = taus_11l * y_eval_sum_bd.unsqueeze(2) - s_k + (k_f - m * taus_11l) * q_fit_bdl
    return total.mean(dim=1) / m


def _prep_sorted_eval(y_eval_bmd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-sort y_eval of shape (B, m, D_Y) along sample dim and build prefix sums."""
    # Transpose to (B, D_Y, m) contiguous for fast searchsorted along last dim
    y_bdm = y_eval_bmd.transpose(1, 2).contiguous()
    y_sorted, _ = torch.sort(y_bdm, dim=2)
    b_sz, d_y, _ = y_sorted.shape
    zeros = torch.zeros((b_sz, d_y, 1), dtype=torch.float64, device=y_sorted.device)
    prefix = torch.cat([zeros, torch.cumsum(y_sorted, dim=2)], dim=2)
    s_m = prefix[:, :, -1]
    return y_sorted, prefix, s_m


def cross_fitted_per_tau_divergence_batch(
    y_p: torch.Tensor,
    y_q: torch.Tensor,
    taus: Sequence[float],
    n_folds: Optional[int] = None,
    folds_by_n: Optional[Dict[int, int]] = None,
    batch_pairs: int = 150,
) -> Tuple[np.ndarray, bool, int]:
    """Compute cross-fitted symmetric pinball divergence D_hat_{rho_tau}(P, Q) for all pairs & taus.

    Args:
        y_p: (P, n, D_Y) float64
        y_q: (P, n, D_Y) float64
        taus: sequence of L quantile levels in (0, 1)

    Returns:
        (div_pl of shape (P, L) float64, is_cross_fitted bool, fit_size_min int)
    """
    p_total, n_s, _ = y_p.shape
    if y_q.shape != y_p.shape:
        raise ValueError(f"Expected equal shapes, got {y_p.shape} vs {y_q.shape}")
    dev = y_p.device
    taus_t = torch.as_tensor(np.asarray(taus, dtype=np.float64), dtype=torch.float64, device=dev)
    l_pts = int(taus_t.shape[0])
    out = np.empty((p_total, l_pts), dtype=np.float64)

    if n_s < 2:
        # n == 1: cross-fitting impossible; biased 1-point naive plug-in fallback
        # 0.5 * (rho_tau(y_q - y_p) + rho_tau(y_p - y_q)) == 0.5 * |y_q - y_p|
        with torch.no_grad():
            abs_diff = 0.5 * torch.abs(y_q[:, 0, :].to(torch.float64) - y_p[:, 0, :].to(torch.float64)).mean(dim=1)
            arr = abs_diff.detach().cpu().numpy()
        out[:] = arr[:, None]
        return out, False, 1

    k_folds = int(n_folds) if n_folds is not None else resolve_n_folds(n_s, folds_by_n)
    spec = build_kfold_splits(n_s, k_folds)
    taus_11l = taus_t.view(1, 1, l_pts)

    fold_tensors = [
        (
            torch.as_tensor(fit_idx, dtype=torch.long, device=dev),
            torch.as_tensor(eval_idx, dtype=torch.long, device=dev),
        )
        for fit_idx, eval_idx in spec.folds
    ]

    b_step = max(16, int(batch_pairs))
    with torch.no_grad():
        for start in range(0, p_total, b_step):
            end = min(start + b_step, p_total)
            yp_b = y_p[start:end].to(torch.float64)
            yq_b = y_q[start:end].to(torch.float64)
            acc = torch.zeros((end - start, l_pts), dtype=torch.float64, device=dev)

            for fit_t, eval_t in fold_tensors:
                # empirical_quantiles_linear_torch returns (B, L, D_Y) -> transpose to (B, D_Y, L)
                qp_fit = empirical_quantiles_linear_torch(yp_b.index_select(1, fit_t), taus_t).transpose(1, 2).contiguous()
                qq_fit = empirical_quantiles_linear_torch(yq_b.index_select(1, fit_t), taus_t).transpose(1, 2).contiguous()

                yp_s, yp_pre, yp_sum = _prep_sorted_eval(yp_b.index_select(1, eval_t))
                yq_s, yq_pre, yq_sum = _prep_sorted_eval(yq_b.index_select(1, eval_t))

                s_pq = _mean_pinball_batch(yq_s, yq_pre, yq_sum, qp_fit, taus_11l)
                s_qq = _mean_pinball_batch(yq_s, yq_pre, yq_sum, qq_fit, taus_11l)
                s_qp = _mean_pinball_batch(yp_s, yp_pre, yp_sum, qq_fit, taus_11l)
                s_pp = _mean_pinball_batch(yp_s, yp_pre, yp_sum, qp_fit, taus_11l)

                acc += 0.5 * ((s_pq - s_qq) + (s_qp - s_pp))

            acc /= float(spec.n_folds)
            out[start:end] = acc.detach().cpu().numpy()

    return out, True, spec.fit_size_min
