"""Comprehensive distribution structure evaluation metrics for DCLF-MVP1.1.

Metrics implemented:
    1. Posterior-SW2 (MC-SW2) & Posterior-SW2^2: weighted empirical P_hat(Y|X) vs P(Y|X).
    2. Test Energy Score: proper scoring rule on observed test trajectories Y_test.
    3. Conditional Mean RMSE: ||mu_hat(X) - mu(X)||_2.
    4. Conditional Covariance Error (relative Frobenius) & Correlation Matrix Error.
    5. Variogram Score (p=0.5, lags {1, 2, 4, 8, 16}): temporal dependence evaluation.
    6. Tail Quantile Error (0.01, 0.05, 0.95, 0.99) vs exact analytical posterior quantiles
       + empirical Tail Coverage Error.
    7. Distance Alignment with Posterior Oracle: Spearman rank correlation, Top-K Recall, Top-K Jaccard.
    8. Effective Sample Size N_eff = 1 / sum_j a_ij^2.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch

from experiments.mvp1_1.src.metric_methods import (
    full_ref_energy_score_torch,
    precompute_future_distance_matrices,
)


def compute_posterior_sw2_batch(
    weights: np.ndarray,
    ref_futures: np.ndarray,
    posterior_samples: np.ndarray,
    projections: np.ndarray,
    quantile_grid_points: int = 256,
    device: Optional[torch.device] = None,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute MC-SW2 and MC-SW2^2 between weighted empirical P_hat_i and Posterior Oracle samples.

    Exploits the fact that `ref_futures @ projections.T` is identical for all queries so it is
    sorted only ONCE, enabling vectorized GPU/CPU searchsorted weighted quantile computation.

    Args:
        weights: (N, N_ref), non-negative rows summing to 1.
        ref_futures: (N_ref, H, C_Y).
        posterior_samples: (N, S, H, C_Y) drawn from exact P(Y | X_i).
        projections: (M, H * C_Y) isotropic unit vectors.

    Returns:
        sw2: (N,) containing Posterior-SW2 (MC-SW2).
        sw2_sq: (N,) containing Posterior-SW2^2.
    """
    n_q, n_ref = weights.shape
    s_post = posterior_samples.shape[1]
    m_proj = projections.shape[0]
    q_pts = int(quantile_grid_points)

    rf_flat = ref_futures.reshape(n_ref, -1).astype(np.float64)
    proj_t = np.asarray(projections, dtype=np.float64).T  # (D_Y, M)

    # Sort reference projections ONCE: shape (N_ref, M)
    ref_proj = rf_flat @ proj_t
    ref_order = np.argsort(ref_proj, axis=0, kind="mergesort")          # (N_ref, M)
    ref_sorted = np.take_along_axis(ref_proj, ref_order, axis=0)        # (N_ref, M)

    u_grid = (np.arange(q_pts, dtype=np.float64) + 0.5) / float(q_pts)  # (Q,)
    post_q_idx = np.clip(np.floor(u_grid * s_post).astype(np.int64), 0, s_post - 1)

    use_gpu = device is not None and device.type == "cuda" and torch.cuda.is_available()
    sw2_sq = np.empty(n_q, dtype=np.float64)

    if use_gpu:
        ref_order_t = torch.tensor(ref_order, dtype=torch.long, device=device)              # (N_ref, M)
        ref_sorted_t = torch.tensor(ref_sorted.T, dtype=torch.float32, device=device)       # (M, N_ref)
        proj_t_gpu = torch.tensor(proj_t, dtype=torch.float32, device=device)               # (D_Y, M)
        u_grid_t = torch.tensor(u_grid, dtype=torch.float32, device=device)                 # (Q,)
        post_idx_t = torch.tensor(post_q_idx, dtype=torch.long, device=device)              # (Q,)

        with torch.no_grad():
            for start in range(0, n_q, batch_size):
                end = min(start + batch_size, n_q)
                bsz = end - start

                # Weighted empirical quantiles for batch
                w_b = torch.tensor(weights[start:end], dtype=torch.float32, device=device)  # (B, N_ref)
                w_b = w_b / torch.clamp(w_b.sum(dim=1, keepdim=True), min=1e-12)
                # Gather weights in reference-sorted order: (B, N_ref, M) -> (B, M, N_ref)
                w_sorted = w_b[:, ref_order_t].permute(0, 2, 1).contiguous()
                cdf = torch.cumsum(w_sorted, dim=2)
                cdf[:, :, -1] = 1.0

                u_exp = u_grid_t.view(1, 1, q_pts).expand(bsz, m_proj, q_pts).contiguous()
                q_idx = torch.searchsorted(cdf, u_exp, right=False).clamp(0, n_ref - 1)      # (B, M, Q)
                p_quant = torch.gather(
                    ref_sorted_t.unsqueeze(0).expand(bsz, m_proj, n_ref), dim=2, index=q_idx
                )  # (B, M, Q)

                # Posterior Oracle sample quantiles for batch
                ps_b = torch.tensor(
                    posterior_samples[start:end].reshape(bsz, s_post, -1),
                    dtype=torch.float32,
                    device=device,
                )
                post_proj = torch.matmul(ps_b, proj_t_gpu).permute(0, 2, 1)  # (B, M, S)
                post_sorted, _ = torch.sort(post_proj, dim=2)
                q_quant = post_sorted[:, :, post_idx_t]                      # (B, M, Q)

                batch_sq = torch.mean((p_quant - q_quant) ** 2, dim=(1, 2))
                sw2_sq[start:end] = batch_sq.cpu().numpy().astype(np.float64)
    else:
        for i in range(n_q):
            w_i = weights[i].astype(np.float64)
            w_i = w_i / max(float(np.sum(w_i)), 1e-12)
            w_sorted = w_i[ref_order]  # (N_ref, M)
            cdf = np.cumsum(w_sorted, axis=0)
            cdf[-1, :] = 1.0

            p_quant = np.empty((q_pts, m_proj), dtype=np.float64)
            for m in range(m_proj):
                idx = np.clip(np.searchsorted(cdf[:, m], u_grid, side="left"), 0, n_ref - 1)
                p_quant[:, m] = ref_sorted[idx, m]

            ps_i = posterior_samples[i].reshape(s_post, -1).astype(np.float64)
            q_proj = np.sort(ps_i @ proj_t, axis=0)
            q_quant = q_proj[post_q_idx, :]
            sw2_sq[i] = float(np.mean((p_quant - q_quant) ** 2))

    sw2 = np.sqrt(np.maximum(sw2_sq, 0.0))
    return sw2, sw2_sq


def compute_test_energy_score(
    weights: np.ndarray,
    ref_futures: np.ndarray,
    test_futures: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Compute per-query Test Energy Score on full reference library."""
    d_tr, m_rr = precompute_future_distance_matrices(test_futures, ref_futures, device)
    with torch.no_grad():
        w_t = torch.tensor(weights, dtype=torch.float32, device=device)
        es = full_ref_energy_score_torch(w_t, d_tr, m_rr)
        return es.cpu().numpy().astype(np.float64)


def _cov_to_corr(cov: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    diag = np.sqrt(np.maximum(np.diagonal(cov, axis1=1, axis2=2), eps))
    denom = diag[:, :, None] * diag[:, None, :]
    corr = cov / np.maximum(denom, eps)
    return np.clip(corr, -1.0, 1.0)


def compute_mean_and_covariance_errors(
    weights: np.ndarray,
    ref_futures: np.ndarray,
    true_means: np.ndarray,
    true_covs: np.ndarray,
    device: Optional[torch.device] = None,
    eps: float = 1e-8,
) -> Dict[str, np.ndarray]:
    """Compute per-query Mean L2 error, Cov relative Frobenius error, and Corr relative Frobenius error."""
    n_q, n_ref = weights.shape
    rf = ref_futures.reshape(n_ref, -1).astype(np.float64)
    d_y = rf.shape[1]
    tm = true_means.reshape(n_q, d_y).astype(np.float64)
    tc = true_covs.astype(np.float64)

    w = weights.astype(np.float64)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    est_mean = w @ rf  # (N, D_Y)
    mean_sq_err = np.sum((est_mean - tm) ** 2, axis=1)
    mean_l2_err = np.sqrt(mean_sq_err)

    # Weighted empirical covariance: sum_j w_{ij} Y_j Y_j^T - mu_hat mu_hat^T
    use_gpu = device is not None and device.type == "cuda" and torch.cuda.is_available()
    if use_gpu:
        with torch.no_grad():
            rf_t = torch.tensor(rf, dtype=torch.float32, device=device)
            w_t = torch.tensor(w, dtype=torch.float32, device=device)
            em_t = torch.tensor(est_mean, dtype=torch.float32, device=device)
            # Second moment per query: (N, D_Y, D_Y) via batched weighted matmul
            est_cov = np.empty((n_q, d_y, d_y), dtype=np.float64)
            for start in range(0, n_q, 128):
                end = min(start + 128, n_q)
                wb = w_t[start:end]  # (B, N_ref)
                # (B, N_ref, D) * (B, N_ref, 1) -> bmm with (1, N_ref, D)
                sec = torch.einsum("bn,ni,nj->bij", wb, rf_t, rf_t)
                mb = em_t[start:end]
                cov_b = sec - torch.einsum("bi,bj->bij", mb, mb)
                cov_b = 0.5 * (cov_b + cov_b.transpose(1, 2))
                est_cov[start:end] = cov_b.cpu().numpy().astype(np.float64)
    else:
        sec = np.einsum("bn,ni,nj->bij", w, rf, rf)
        est_cov = sec - np.einsum("bi,bj->bij", est_mean, est_mean)
        est_cov = 0.5 * (est_cov + np.swapaxes(est_cov, 1, 2))

    cov_diff_norm = np.linalg.norm(est_cov - tc, ord="fro", axis=(1, 2))
    cov_true_norm = np.linalg.norm(tc, ord="fro", axis=(1, 2))
    cov_rel_err = cov_diff_norm / (cov_true_norm + eps)

    est_corr = _cov_to_corr(est_cov, eps=eps)
    true_corr = _cov_to_corr(tc, eps=eps)
    corr_diff_norm = np.linalg.norm(est_corr - true_corr, ord="fro", axis=(1, 2))
    corr_true_norm = np.linalg.norm(true_corr, ord="fro", axis=(1, 2))
    corr_rel_err = corr_diff_norm / (corr_true_norm + eps)

    return {
        "mean_sq_err": mean_sq_err,
        "mean_l2_err": mean_l2_err,
        "cov_rel_err": cov_rel_err,
        "corr_rel_err": corr_rel_err,
    }


def compute_variogram_score(
    weights: np.ndarray,
    ref_futures: np.ndarray,
    test_futures: np.ndarray,
    p: float = 0.5,
    lags: Sequence[int] = (1, 2, 4, 8, 16),
) -> np.ndarray:
    """Compute per-query Variogram Score across specified temporal lags (lower is better).

    VS(P_i, y_i) = (1 / N_pairs) * sum_{c, lag, t} (|y_{t,c} - y_{t+lag,c}|^p - E_{P_i}|Y_{t,c} - Y_{t+lag,c}|^p)^2
    """
    n_q = weights.shape[0]
    w = weights.astype(np.float64)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    rf = ref_futures.astype(np.float64)   # (N_ref, H, C_Y)
    tf = test_futures.astype(np.float64)  # (N_q, H, C_Y)
    h_len = rf.shape[1]

    total_sq = np.zeros(n_q, dtype=np.float64)
    total_pairs = 0
    for lag in lags:
        lag_i = int(lag)
        if lag_i <= 0 or lag_i >= h_len:
            continue
        # Shapes: (N_ref, (H - lag) * C_Y) and (N_q, (H - lag) * C_Y)
        ref_diff_p = (np.abs(rf[:, :-lag_i, :] - rf[:, lag_i:, :]) ** float(p)).reshape(rf.shape[0], -1)
        test_diff_p = (np.abs(tf[:, :-lag_i, :] - tf[:, lag_i:, :]) ** float(p)).reshape(n_q, -1)
        exp_diff_p = w @ ref_diff_p  # (N_q, M_pairs)
        total_sq += np.sum((test_diff_p - exp_diff_p) ** 2, axis=1)
        total_pairs += ref_diff_p.shape[1]

    return total_sq / max(float(total_pairs), 1.0)


def compute_tail_quantile_and_coverage_errors(
    weights: np.ndarray,
    ref_futures: np.ndarray,
    test_futures: np.ndarray,
    true_quantiles: np.ndarray,
    probs: Sequence[float] = (0.01, 0.05, 0.95, 0.99),
    device: Optional[torch.device] = None,
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    """Compare weighted empirical marginal quantiles against exact analytical posterior quantiles.

    Args:
        weights: (N_q, N_ref)
        ref_futures: (N_ref, H, C_Y)
        test_futures: (N_q, H, C_Y)
        true_quantiles: (N_q, len(probs), H, C_Y) from PosteriorOracle.posterior_quantiles()
    """
    n_q, n_ref = weights.shape
    n_probs = len(probs)
    rf_flat = ref_futures.reshape(n_ref, -1).astype(np.float64)  # (N_ref, D_Y)
    tf_flat = test_futures.reshape(n_q, -1).astype(np.float64)   # (N_q, D_Y)
    d_y = rf_flat.shape[1]
    tq_flat = true_quantiles.reshape(n_q, n_probs, d_y).astype(np.float64)

    # Sort reference coordinates ONCE: (N_ref, D_Y)
    ref_order = np.argsort(rf_flat, axis=0, kind="mergesort")
    ref_sorted = np.take_along_axis(rf_flat, ref_order, axis=0)
    probs_arr = np.asarray(probs, dtype=np.float64)

    est_q = np.empty((n_q, n_probs, d_y), dtype=np.float64)
    use_gpu = device is not None and device.type == "cuda" and torch.cuda.is_available()

    if use_gpu:
        ref_order_t = torch.tensor(ref_order, dtype=torch.long, device=device)        # (N_ref, D_Y)
        ref_sorted_t = torch.tensor(ref_sorted.T, dtype=torch.float32, device=device) # (D_Y, N_ref)
        probs_t = torch.tensor(probs_arr, dtype=torch.float32, device=device)         # (P,)
        with torch.no_grad():
            for start in range(0, n_q, batch_size):
                end = min(start + batch_size, n_q)
                bsz = end - start
                w_b = torch.tensor(weights[start:end], dtype=torch.float32, device=device)
                w_b = w_b / torch.clamp(w_b.sum(dim=1, keepdim=True), min=1e-12)
                w_sorted = w_b[:, ref_order_t].permute(0, 2, 1).contiguous()          # (B, D_Y, N_ref)
                cdf = torch.cumsum(w_sorted, dim=2)
                cdf[:, :, -1] = 1.0
                p_exp = probs_t.view(1, 1, n_probs).expand(bsz, d_y, n_probs).contiguous()
                idx = torch.searchsorted(cdf, p_exp, right=False).clamp(0, n_ref - 1) # (B, D_Y, P)
                q_b = torch.gather(
                    ref_sorted_t.unsqueeze(0).expand(bsz, d_y, n_ref), dim=2, index=idx
                )  # (B, D_Y, P)
                est_q[start:end] = q_b.permute(0, 2, 1).cpu().numpy().astype(np.float64)
    else:
        for i in range(n_q):
            w_i = weights[i].astype(np.float64)
            w_i = w_i / max(float(np.sum(w_i)), 1e-12)
            w_sorted = w_i[ref_order]
            cdf = np.cumsum(w_sorted, axis=0)
            cdf[-1, :] = 1.0
            for d in range(d_y):
                idx = np.clip(np.searchsorted(cdf[:, d], probs_arr, side="left"), 0, n_ref - 1)
                est_q[i, :, d] = ref_sorted[idx, d]

    abs_err = np.abs(est_q - tq_flat)  # (N_q, P, D_Y)
    per_prob_mae = np.mean(abs_err, axis=2)  # (N_q, P)
    tail_error = np.mean(per_prob_mae, axis=1)  # (N_q,)

    # Empirical coverage at each quantile level across all (N_q, D_Y) observations
    cov_errors = []
    cov_rates = {}
    for pi, p_val in enumerate(probs_arr):
        emp_cdf_rate = float(np.mean(tf_flat <= est_q[:, pi, :]))
        cov_rates[float(p_val)] = emp_cdf_rate
        cov_errors.append(abs(emp_cdf_rate - float(p_val)))

    # Per-query coverage calibration error across coordinates D_Y
    per_query_cov_err = np.mean(
        [np.abs(np.mean(tf_flat <= est_q[:, pi, :], axis=1) - float(p_val)) for pi, p_val in enumerate(probs_arr)],
        axis=0,
    )

    out = {
        "tail_error": tail_error,
        "tail_coverage_error_per_query": per_query_cov_err,
        "dataset_tail_coverage_error": float(np.mean(cov_errors)),
    }
    for pi, p_val in enumerate(probs_arr):
        tag = f"q{int(round(p_val * 100)):02d}_err"
        out[tag] = per_prob_mae[:, pi]
    return out


def compute_oracle_distance_alignment(
    method_dist: np.ndarray,
    oracle_dist: np.ndarray,
    recall_k: int = 30,
) -> Dict[str, np.ndarray]:
    """Measure alignment between learned/baseline history distance and Posterior Oracle distance.

    Returns per-query:
        - spearman: Spearman rank correlation across all N_ref reference samples.
        - topk_recall: |TopK(method) cap TopK(oracle)| / K.
        - topk_jaccard: |TopK(method) cap TopK(oracle)| / |TopK(method) cup TopK(oracle)|.
    """
    n_q, n_r = method_dist.shape
    k = min(int(recall_k), n_r)

    spearmans = np.empty(n_q, dtype=np.float64)
    recalls = np.empty(n_q, dtype=np.float64)
    jaccards = np.empty(n_q, dtype=np.float64)

    m_topk = np.argpartition(method_dist, kth=k - 1, axis=1)[:, :k]
    o_topk = np.argpartition(oracle_dist, kth=k - 1, axis=1)[:, :k]

    for i in range(n_q):
        rho, _ = spearmanr(method_dist[i], oracle_dist[i])
        spearmans[i] = 0.0 if np.isnan(rho) else float(rho)

        s_m = set(m_topk[i].tolist())
        s_o = set(o_topk[i].tolist())
        inter = len(s_m.intersection(s_o))
        union = len(s_m.union(s_o))
        recalls[i] = inter / float(k)
        jaccards[i] = inter / float(max(union, 1))

    return {
        "spearman": spearmans,
        "topk_recall": recalls,
        "topk_jaccard": jaccards,
    }
