"""Ranking stability metrics across Monte Carlo replicates (Section 7.5):
Spearman, Kendall, Pairwise Ranking Accuracy, Top-K Recall, and cross-replicate rank consistency.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr


def pairwise_ranking_accuracy(
    pred: np.ndarray,
    target: np.ndarray,
    tie_eps: float = 1e-12,
) -> float:
    """Exact fraction of strictly ordered target pairs (p1, p2) correctly ordered by pred."""
    x = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    dy = y[:, None] - y[None, :]
    valid = dy > float(tie_eps)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return float("nan")
    dx = x[:, None] - x[None, :]
    concordant = np.sum((dx > float(tie_eps)) & valid)
    ties_pred = np.sum((np.abs(dx) <= float(tie_eps)) & valid)
    return float((concordant + 0.5 * ties_pred) / float(n_valid))


def top_k_recall_smallest(
    pred: np.ndarray,
    target: np.ndarray,
    k: int,
) -> float:
    """Recall@K for retrieving the K closest pairs (smallest true divergence)."""
    x = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    n = len(y)
    k_eff = min(int(k), n)
    if k_eff <= 0 or (np.max(y) - np.min(y) <= 1e-12):
        return float("nan")
    true_top = set(np.argsort(y, kind="mergesort")[:k_eff].tolist())
    pred_top = set(np.argsort(x, kind="mergesort")[:k_eff].tolist())
    return float(len(true_top.intersection(pred_top)) / float(k_eff))


def compute_ranking_stability_metrics(
    est_pr: np.ndarray,
    target_p: np.ndarray,
    top_ks: Sequence[int] = (10, 30, 50),
) -> Dict[str, float]:
    """Compute Spearman, Kendall, Pairwise Ranking Accuracy, Top-K Recall, and replicate consistency.

    Args:
        est_pr: (P, R) float64 finite-sample estimates.
        target_p: (P,) float64 target divergence (either same-score Oracle or Oracle SW2).
    """
    est = np.asarray(est_pr, dtype=np.float64)
    tgt = np.asarray(target_p, dtype=np.float64)
    n_p, n_r = est.shape
    tgt_constant = (np.max(tgt) - np.min(tgt)) <= 1e-12

    spearmans = np.full(n_r, np.nan, dtype=np.float64)
    kendalls = np.full(n_r, np.nan, dtype=np.float64)
    pair_accs = np.full(n_r, np.nan, dtype=np.float64)
    recalls = {int(k): np.full(n_r, np.nan, dtype=np.float64) for k in top_ks}

    ranks_rp = np.empty((n_r, n_p), dtype=np.float64)
    for r in range(n_r):
        col = est[:, r]
        ranks_rp[r] = rankdata(col)
        col_const = (np.max(col) - np.min(col)) <= 1e-15
        if tgt_constant or col_const:
            spearmans[r] = 0.0 if tgt_constant else 0.0
            kendalls[r] = 0.0 if tgt_constant else 0.0
            pair_accs[r] = 0.5 if tgt_constant else 0.5
            for k in top_ks:
                recalls[int(k)][r] = float(min(int(k), n_p)) / float(n_p) if tgt_constant else float("nan")
        else:
            sp = spearmanr(col, tgt).statistic
            kt = kendalltau(col, tgt).statistic
            spearmans[r] = float(sp) if np.isfinite(sp) else 0.0
            kendalls[r] = float(kt) if np.isfinite(kt) else 0.0
            pair_accs[r] = pairwise_ranking_accuracy(col, tgt)
            for k in top_ks:
                recalls[int(k)][r] = top_k_recall_smallest(col, tgt, k=int(k))

    # Cross-replicate ranking consistency: mean off-diagonal Spearman correlation between replicates
    if n_r >= 2:
        # Check non-constant rows
        row_std = np.std(ranks_rp, axis=1)
        if np.all(row_std > 1e-12):
            corr_rr = np.corrcoef(ranks_rp)
            off_mask = ~np.eye(n_r, dtype=bool)
            rep_consistency = float(np.nanmean(corr_rr[off_mask]))
        else:
            rep_consistency = 0.0
    else:
        rep_consistency = float("nan")

    out: Dict[str, float] = {
        "target_is_constant": float(1.0 if tgt_constant else 0.0),
        "spearman_mean": float(np.nanmean(spearmans)),
        "spearman_std": float(np.nanstd(spearmans, ddof=1)) if n_r > 1 else 0.0,
        "spearman_median": float(np.nanmedian(spearmans)),
        "kendall_mean": float(np.nanmean(kendalls)),
        "kendall_std": float(np.nanstd(kendalls, ddof=1)) if n_r > 1 else 0.0,
        "pairwise_acc_mean": float(np.nanmean(pair_accs)),
        "pairwise_acc_std": float(np.nanstd(pair_accs, ddof=1)) if n_r > 1 else 0.0,
        "replicate_rank_consistency": rep_consistency,
    }
    for k in top_ks:
        ki = int(k)
        out[f"recall_at_{ki}_mean"] = float(np.nanmean(recalls[ki]))
        out[f"recall_at_{ki}_std"] = float(np.nanstd(recalls[ki], ddof=1)) if n_r > 1 else 0.0
    return out
