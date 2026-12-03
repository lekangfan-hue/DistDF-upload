"""Differentiable float64 single-trajectory Energy Score (ES) & Variogram Score (VS) losses.

Strictly enforces Section 5:
  - Uses ONLY a single realized future trajectory Y_i per query and Y_j per reference.
  - Distance normalization per query: d_norm_ij = d_ij / (detach(median_j(d_ij)) + eps).
  - Weights: w_ij = softmax(-d_norm_ij / tau_train), strictly non-negative, row sums == 1.
  - Energy Score (beta=1, float64) with precomputed Ref-Ref and Query-Ref distance matrices:
        L_ES(i) = sum_j w_ij ||Y_j - Y_i||_2 - 0.5 sum_{j,k} w_ij w_ik ||Y_j - Y_k||_2
  - Variogram Score (p=1, lags=[1,2,4,8,16], normalize_per_lag=True, float64):
        m_hat_i,ab = sum_j w_ij |Y_j,a - Y_j,b|
        L_VS(i) = sum_(a,b) v_ab (|Y_i,a - Y_i,b| - m_hat_i,ab)^2
  - Baseline scales s_ES, s_VS computed strictly on Train (uniform-weight baseline median) and fixed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import torch

from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import (
    VariogramPairSpec,
    build_variogram_pairs,
)


@dataclass
class PrecomputedSingleTrajScoreTensors:
    """Precomputed float64 future distance & variogram moment tensors on target device."""

    d_qr: torch.Tensor         # (N_q, N_r) float64 ||Y_i^q - Y_j^r||_2
    d_rr: torch.Tensor         # (N_r, N_r) float64 ||Y_j^r - Y_k^r||_2
    g_q: torch.Tensor          # (N_q, N_pairs) float64 |Y_{i,a}^q - Y_{i,b}^q|^p
    g_r: torch.Tensor          # (N_r, N_pairs) float64 |Y_{j,a}^r - Y_{j,b}^r|^p
    v_ab: torch.Tensor         # (N_pairs,) float64 normalized variogram pair weights
    pair_spec: VariogramPairSpec


def build_single_traj_score_tensors(
    query_futures: np.ndarray,
    ref_futures: np.ndarray,
    H: int,
    C_Y: int,
    temporal_lags: Sequence[int] = (1, 2, 4, 8, 16),
    normalize_per_lag: bool = True,
    include_cross_variable: bool = False,
    cross_variable_weight: float = 0.25,
    vs_p: float = 1.0,
    es_beta: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> PrecomputedSingleTrajScoreTensors:
    """Precompute exact float64 ||Y_q - Y_r||^beta, ||Y_r - Y_r'||^beta, and |Y_a - Y_b|^p."""
    qf = np.asarray(query_futures, dtype=np.float64).reshape(query_futures.shape[0], -1)
    rf = np.asarray(ref_futures, dtype=np.float64).reshape(ref_futures.shape[0], -1)

    qf_t = torch.as_tensor(qf, dtype=torch.float64, device=device)
    rf_t = torch.as_tensor(rf, dtype=torch.float64, device=device)

    # Exact float64 Euclidean pairwise distance matrices
    d_qr = torch.cdist(qf_t, rf_t, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    d_rr = torch.cdist(rf_t, rf_t, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    d_rr.fill_diagonal_(0.0)
    if abs(float(es_beta) - 1.0) > 1e-12:
        d_qr = d_qr.pow(float(es_beta))
        d_rr = d_rr.pow(float(es_beta))

    pair_spec = build_variogram_pairs(
        H=int(H),
        C_Y=int(C_Y),
        temporal_lags=temporal_lags,
        normalize_per_lag=normalize_per_lag,
        include_cross_variable=include_cross_variable,
        cross_variable_weight=cross_variable_weight,
    )
    ia = torch.as_tensor(pair_spec.idx_a, dtype=torch.long, device=device)
    ib = torch.as_tensor(pair_spec.idx_b, dtype=torch.long, device=device)
    g_q = torch.abs(qf_t[:, ia] - qf_t[:, ib])
    g_r = torch.abs(rf_t[:, ia] - rf_t[:, ib])
    if abs(float(vs_p) - 1.0) > 1e-12:
        g_q = g_q.pow(float(vs_p))
        g_r = g_r.pow(float(vs_p))
    v_ab = torch.as_tensor(pair_spec.weights, dtype=torch.float64, device=device)

    return PrecomputedSingleTrajScoreTensors(
        d_qr=d_qr,
        d_rr=d_rr,
        g_q=g_q,
        g_r=g_r,
        v_ab=v_ab,
        pair_spec=pair_spec,
    )


def normalize_distances_and_softmax_weights(
    dist_sq_br: torch.Tensor,
    tau: float = 0.2,
    eps: float = 1.0e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-query detached median distance normalization + float64 Softmax weights (Section 6.2).

    Args:
        dist_sq_br: (B, N_r) pairwise distances d_theta(X_i, X_j).
        tau: temperature parameter (fixed 0.2 during training).
    Returns:
        (weights_br in float64, n_eff_b in float64)
    """
    d64 = dist_sq_br.to(torch.float64)
    med = torch.median(d64, dim=1, keepdim=True).values.detach()
    d_norm = d64 / (med + float(eps))
    logits = -d_norm / float(tau)
    w = torch.softmax(logits, dim=1)
    n_eff = 1.0 / torch.clamp(torch.sum(w * w, dim=1), min=1e-15)
    return w, n_eff


def energy_score_loss_batch(
    weights_br: torch.Tensor,
    d_qr_br: torch.Tensor,
    d_rr_rr: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable float64 Energy Score per query: (B,)."""
    w = weights_br.to(torch.float64)
    term1 = torch.sum(w * d_qr_br, dim=1)
    # 0.5 * sum_{j,k} w_ij w_ik D_jk == 0.5 * sum_j w_ij (W D_rr)_ij
    term2 = 0.5 * torch.sum(w * (w @ d_rr_rr), dim=1)
    return term1 - term2


def variogram_score_loss_batch(
    weights_br: torch.Tensor,
    g_q_bp: torch.Tensor,
    g_r_rp: torch.Tensor,
    v_ab_p: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable float64 Variogram Score per query: (B,)."""
    w = weights_br.to(torch.float64)
    m_hat = w @ g_r_rp  # (B, N_pairs)
    diff_sq = (g_q_bp - m_hat) ** 2
    return torch.sum(diff_sq * v_ab_p.unsqueeze(0), dim=1)


def fit_train_score_baseline_scales(
    train_tensors: PrecomputedSingleTrajScoreTensors,
    eps: float = 1.0e-8,
) -> Dict[str, float]:
    """Fit fixed s_ES and s_VS strictly on Training split using uniform-weight baseline median (Section 5.4)."""
    n_q, n_r = train_tensors.d_qr.shape
    with torch.no_grad():
        w_unif = torch.full((n_q, n_r), 1.0 / float(n_r), dtype=torch.float64, device=train_tensors.d_qr.device)
        es_vals = energy_score_loss_batch(w_unif, train_tensors.d_qr, train_tensors.d_rr)
        vs_vals = variogram_score_loss_batch(w_unif, train_tensors.g_q, train_tensors.g_r, train_tensors.v_ab)
        s_es = float(torch.median(es_vals).item())
        s_vs = float(torch.median(vs_vals).item())
    return {
        "s_es": max(s_es, float(eps)),
        "s_vs": max(s_vs, float(eps)),
        "train_unif_es_mean": float(es_vals.mean().item()),
        "train_unif_vs_mean": float(vs_vals.mean().item()),
    }


def energy_score_numpy_reference(
    weights: np.ndarray,
    query_futures: np.ndarray,
    ref_futures: np.ndarray,
    beta: float = 1.0,
) -> np.ndarray:
    """Independent pure-NumPy float64 reference implementation of Energy Score for unit tests & eval."""
    w = np.asarray(weights, dtype=np.float64)
    qf = np.asarray(query_futures, dtype=np.float64).reshape(query_futures.shape[0], -1)
    rf = np.asarray(ref_futures, dtype=np.float64).reshape(ref_futures.shape[0], -1)
    d_qr = np.linalg.norm(qf[:, None, :] - rf[None, :, :], axis=-1) ** float(beta)
    d_rr = np.linalg.norm(rf[:, None, :] - rf[None, :, :], axis=-1) ** float(beta)
    np.fill_diagonal(d_rr, 0.0)
    term1 = np.sum(w * d_qr, axis=1)
    term2 = 0.5 * np.sum(w * (w @ d_rr), axis=1)
    return term1 - term2


def variogram_score_numpy_reference(
    weights: np.ndarray,
    query_futures: np.ndarray,
    ref_futures: np.ndarray,
    pair_spec: VariogramPairSpec,
    p: float = 1.0,
) -> np.ndarray:
    """Independent pure-NumPy float64 reference implementation of Variogram Score for unit tests & eval."""
    w = np.asarray(weights, dtype=np.float64)
    qf = np.asarray(query_futures, dtype=np.float64).reshape(query_futures.shape[0], -1)
    rf = np.asarray(ref_futures, dtype=np.float64).reshape(ref_futures.shape[0], -1)
    gq = np.abs(qf[:, pair_spec.idx_a] - qf[:, pair_spec.idx_b]) ** float(p)
    gr = np.abs(rf[:, pair_spec.idx_a] - rf[:, pair_spec.idx_b]) ** float(p)
    m_hat = w @ gr
    return np.sum(pair_spec.weights[None, :] * ((gq - m_hat) ** 2), axis=1)
