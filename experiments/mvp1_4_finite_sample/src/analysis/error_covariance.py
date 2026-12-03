"""Score estimation error covariance and correlation analysis (Section 8).

Strictly distinguishes:
  1. Conditional sampling error (per-pair centered across replicates):
         e_tilde_{s,p,r} = (D_hat_{s,p,r} - D_s^Oracle(p)) - mean_r(D_hat_{s,p,r} - D_s^Oracle(p))
                         == D_hat_{s,p,r} - mean_r(D_hat_{s,p,r})
     which isolates pure finite-sample estimation error covariance WITHOUT confounding by
     between-pair true distance variation (and is ALSO estimable without any Oracle!).
  2. Uncentered total error second-moment matrix:
         M_e = E[e e^T] = (R-1)/R * Sigma_cond + E[bias_p bias_p^T]
     which captures both systematic finite-sample bias and random sampling covariance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.stats import spearmanr


SCORE_NAMES = ("es", "vs", "qs", "tw")


@dataclass
class ErrorCovarianceResult:
    """Comprehensive error covariance, correlation, bias decomposition, and spectral stability."""

    score_names: Sequence[str]
    cov_cond: np.ndarray              # (S, S) conditional (per-pair centered) sampling error covariance
    cov_uncentered: np.ndarray        # (S, S) uncentered total error second-moment matrix
    bias_outer: np.ndarray            # (S, S) systematic per-pair bias outer product
    mean_bias: np.ndarray             # (S,) average bias per score
    corr_pearson_cond: np.ndarray     # (S, S) Pearson correlation of conditional sampling errors
    corr_spearman_cond: np.ndarray    # (S, S) Spearman correlation of conditional sampling errors
    corr_pearson_uncentered: np.ndarray
    eigenvalues_cond: np.ndarray      # (S,) sorted descending
    eigenvalues_uncentered: np.ndarray
    condition_number_cond: float
    effective_rank_cond: float
    min_eigenvalue_cond: float


def _safe_corr_from_cov(cov: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.maximum(np.diag(cov), 0.0))
    denom = np.outer(d, d)
    out = np.zeros_like(cov, dtype=np.float64)
    valid = denom > 1e-24
    out[valid] = cov[valid] / denom[valid]
    np.fill_diagonal(out, np.where(d > 1e-12, 1.0, 0.0))
    return np.clip(out, -1.0, 1.0)


def _spectral_diagnostics(mat: np.ndarray) -> Dict[str, float | np.ndarray]:
    sym = 0.5 * (mat + mat.T)
    eigs = np.linalg.eigvalsh(sym)[::-1]  # descending
    pos = np.maximum(eigs, 0.0)
    s = float(np.sum(pos))
    if s > 1e-24:
        p = pos / s
        p_nz = p[p > 1e-15]
        eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    else:
        eff_rank = 0.0
    max_e = float(eigs[0])
    min_e = float(eigs[-1])
    cond = float(max_e / max(min_e, 1e-15)) if max_e > 0.0 else float("inf")
    return {
        "eigenvalues": eigs,
        "min_eig": min_e,
        "cond": cond,
        "effective_rank": eff_rank,
    }


def compute_error_covariance(
    est_spr: np.ndarray,
    oracle_sp: Optional[np.ndarray] = None,
    scales_s: Optional[np.ndarray] = None,
    score_names: Sequence[str] = SCORE_NAMES,
) -> ErrorCovarianceResult:
    """Compute conditional (centered) and uncentered error covariance matrices.

    Args:
        est_spr: (S, P, R) float64 finite-sample estimates for S scores, P pairs, R replicates.
        oracle_sp: (S, P) float64 Oracle divergences. If None, computes Oracle-free centered replicate
                   covariance only (bias_outer=0, cov_uncentered=cov_cond).
        scales_s: optional (S,) positive scaling divisors (strictly fit on Training split).
    """
    est = np.asarray(est_spr, dtype=np.float64)
    if est.ndim != 3:
        raise ValueError(f"Expected est_spr of shape (S, P, R), got {est.shape}")
    s_dim, p_dim, r_dim = est.shape
    if scales_s is not None:
        sc = np.asarray(scales_s, dtype=np.float64).reshape(s_dim, 1, 1)
        est = est / sc

    # Conditional sampling error: subtract per-pair replicate mean (cancels D^Oracle identically!)
    pair_mean = np.mean(est, axis=2, keepdims=True)  # (S, P, 1)
    e_tilde = est - pair_mean                         # (S, P, R)
    e_tilde_flat = e_tilde.reshape(s_dim, p_dim * r_dim)

    denom_cond = float(max(p_dim * max(r_dim - 1, 1), 1))
    cov_cond = (e_tilde_flat @ e_tilde_flat.T) / denom_cond
    cov_cond = 0.5 * (cov_cond + cov_cond.T)

    if oracle_sp is not None:
        orc = np.asarray(oracle_sp, dtype=np.float64)
        if scales_s is not None:
            orc = orc / np.asarray(scales_s, dtype=np.float64).reshape(s_dim, 1)
        e_raw = est - orc[:, :, None]
        e_raw_flat = e_raw.reshape(s_dim, p_dim * r_dim)
        cov_uncentered = (e_raw_flat @ e_raw_flat.T) / float(p_dim * r_dim)
        cov_uncentered = 0.5 * (cov_uncentered + cov_uncentered.T)
        bias_sp = pair_mean[:, :, 0] - orc  # (S, P)
        bias_outer = (bias_sp @ bias_sp.T) / float(p_dim)
        bias_outer = 0.5 * (bias_outer + bias_outer.T)
        mean_bias = np.mean(bias_sp, axis=1)
    else:
        cov_uncentered = cov_cond.copy()
        bias_outer = np.zeros((s_dim, s_dim), dtype=np.float64)
        mean_bias = np.zeros(s_dim, dtype=np.float64)

    corr_p_cond = _safe_corr_from_cov(cov_cond)
    corr_p_unc = _safe_corr_from_cov(cov_uncentered)

    # Spearman correlation of conditional sampling errors across all (P*R) centered draws
    corr_s_cond = np.eye(s_dim, dtype=np.float64)
    for i in range(s_dim):
        for j in range(i + 1, s_dim):
            xi = e_tilde_flat[i]
            xj = e_tilde_flat[j]
            if np.std(xi) > 1e-15 and np.std(xj) > 1e-15:
                val = float(spearmanr(xi, xj).statistic)
                val = val if np.isfinite(val) else 0.0
            else:
                val = 0.0
            corr_s_cond[i, j] = val
            corr_s_cond[j, i] = val

    sp_cond = _spectral_diagnostics(cov_cond)
    sp_unc = _spectral_diagnostics(cov_uncentered)

    return ErrorCovarianceResult(
        score_names=tuple(score_names),
        cov_cond=cov_cond,
        cov_uncentered=cov_uncentered,
        bias_outer=bias_outer,
        mean_bias=mean_bias,
        corr_pearson_cond=corr_p_cond,
        corr_spearman_cond=corr_s_cond,
        corr_pearson_uncentered=corr_p_unc,
        eigenvalues_cond=sp_cond["eigenvalues"],
        eigenvalues_uncentered=sp_unc["eigenvalues"],
        condition_number_cond=float(sp_cond["cond"]),
        effective_rank_cond=float(sp_cond["effective_rank"]),
        min_eigenvalue_cond=float(sp_cond["min_eig"]),
    )
