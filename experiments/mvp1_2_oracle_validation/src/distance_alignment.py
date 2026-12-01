"""Distance alignment metrics: Spearman rank correlation, Top-K Recall, and Top-K Jaccard."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.stats import spearmanr


def compute_topk_recall(method_dist: np.ndarray, oracle_dist: np.ndarray, k: int) -> np.ndarray:
    """Compute per-query Top-K Recall = |N_theta^K(i) cap N_O^K(i)| / K."""
    n_q, n_r = method_dist.shape
    k_eff = min(int(k), n_r)
    m_top = np.argpartition(method_dist, kth=k_eff - 1, axis=1)[:, :k_eff]
    o_top = np.argpartition(oracle_dist, kth=k_eff - 1, axis=1)[:, :k_eff]
    recalls = np.empty(n_q, dtype=np.float64)
    for i in range(n_q):
        inter = len(set(m_top[i].tolist()).intersection(o_top[i].tolist()))
        recalls[i] = inter / float(k_eff)
    return recalls


def compute_topk_jaccard(method_dist: np.ndarray, oracle_dist: np.ndarray, k: int) -> np.ndarray:
    """Compute per-query Top-K Jaccard = |A cap B| / |A cup B|."""
    n_q, n_r = method_dist.shape
    k_eff = min(int(k), n_r)
    m_top = np.argpartition(method_dist, kth=k_eff - 1, axis=1)[:, :k_eff]
    o_top = np.argpartition(oracle_dist, kth=k_eff - 1, axis=1)[:, :k_eff]
    jaccards = np.empty(n_q, dtype=np.float64)
    for i in range(n_q):
        sa = set(m_top[i].tolist())
        sb = set(o_top[i].tolist())
        inter = len(sa.intersection(sb))
        union = len(sa.union(sb))
        jaccards[i] = inter / float(max(union, 1))
    return jaccards


def compute_distance_spearman(method_dist: np.ndarray, oracle_dist: np.ndarray) -> np.ndarray:
    """Compute per-query Spearman rank correlation across all N_ref reference windows."""
    n_q = method_dist.shape[0]
    rhos = np.empty(n_q, dtype=np.float64)
    for i in range(n_q):
        rho, _ = spearmanr(method_dist[i], oracle_dist[i])
        rhos[i] = 0.0 if np.isnan(rho) else float(rho)
    return rhos


def compute_full_alignment_suite(
    method_dist: np.ndarray,
    oracle_dist: np.ndarray,
    ks: Sequence[int] = (10, 30, 50),
) -> Dict[str, np.ndarray]:
    """Compute Spearman, Recall@K, and Jaccard@K for all requested K values."""
    out: Dict[str, np.ndarray] = {
        "distance_spearman": compute_distance_spearman(method_dist, oracle_dist),
    }
    for k in ks:
        ki = int(k)
        out[f"recall_at_{ki}"] = compute_topk_recall(method_dist, oracle_dist, k=ki)
        out[f"jaccard_at_{ki}"] = compute_topk_jaccard(method_dist, oracle_dist, k=ki)
    return out
