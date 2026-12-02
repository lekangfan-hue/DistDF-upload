"""Energy Score (ES) proper score and Scrambled Sobol QMC component divergence matrix.

Important methodological disclosure:
    While the posterior conditional distribution P(Y|X) = sum_k q_k(X) P_k(Y) is analytic,
    E||Z_k - Z_l||_2 for general high-dimensional Gaussian / Student-t mixtures has no general
    closed-form solution. Therefore G_{kl} = E||Z_k - Z_l||_2^beta is computed via high-precision
    Scrambled Sobol QMC (up to 2^18 x 4 scrambles in float64) with explicit convergence tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.special import gammaincinv, ndtri
from scipy.stats import qmc


@dataclass
class ESComponentMatrixResult:
    """Precomputed component distance matrix G_{kl} = E||Z_k - Z_l||_2^beta and QMC diagnostics."""

    G_matrix: np.ndarray            # (K, K) symmetric float64
    G_std_err: np.ndarray           # (K, K) standard error across scrambles
    beta: float
    power_level: int
    n_scrambles: int
    convergence_df: pd.DataFrame


def energy_score_empirical(
    forecast_samples: np.ndarray,
    weights: np.ndarray,
    observation: np.ndarray,
    beta: float = 1.0,
) -> float:
    """Compute proper Energy Score ES_beta(F_hat, y) for weighted empirical forecast (smaller is better).

    Args:
        forecast_samples: (N_ref, ...) reference trajectories
        weights: (N_ref,) non-negative weights summing to 1
        observation: (...) realized future trajectory y
        beta: exponent in (0, 2), default 1.0
    """
    if not (0.0 < beta < 2.0):
        raise ValueError(f"beta must be in (0, 2), got {beta}")
    z = np.asarray(forecast_samples, dtype=np.float64).reshape(forecast_samples.shape[0], -1)
    y = np.asarray(observation, dtype=np.float64).reshape(1, -1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    w = w / np.sum(w)

    d_zy = np.linalg.norm(z - y, axis=1) ** beta
    term1 = float(np.sum(w * d_zy))

    # Pairwise ||Z_i - Z_j||^beta
    diff_sq = np.maximum(
        np.sum(z ** 2, axis=1)[:, None] + np.sum(z ** 2, axis=1)[None, :] - 2.0 * (z @ z.T),
        0.0,
    )
    d_zz = np.sqrt(diff_sq) ** beta
    term2 = 0.5 * float(w @ d_zz @ w)
    return term1 - term2


def _sample_component_from_sobol(
    u_gauss: np.ndarray,
    u_chi2: np.ndarray,
    mean_k: np.ndarray,
    chol_k: np.ndarray,
    nu_k: Optional[float],
    device: torch.device,
) -> torch.Tensor:
    """Transform Sobol uniforms into exact component draws on device in strict float64."""
    z_std = ndtri(u_gauss)  # (B, D_Y) float64
    z_t = torch.as_tensor(z_std, dtype=torch.float64, device=device)
    chol_t = torch.as_tensor(chol_k, dtype=torch.float64, device=device)
    mean_t = torch.as_tensor(mean_k, dtype=torch.float64, device=device)
    y = z_t @ chol_t.T
    if nu_k is not None:
        if nu_k <= 2.0:
            raise ValueError(f"Student-t requires nu > 2, got {nu_k}")
        chi2_draws = 2.0 * gammaincinv(0.5 * float(nu_k), u_chi2)  # exact inverse chi2 CDF
        scale = np.sqrt((float(nu_k) - 2.0) / np.maximum(chi2_draws, 1e-15))
        scale_t = torch.as_tensor(scale, dtype=torch.float64, device=device).unsqueeze(1)
        y = y * scale_t
    return y + mean_t.unsqueeze(0)


def precompute_component_es_matrix_qmc(
    generator,
    power_levels: List[int] = (12, 14, 16, 18),
    n_scrambles: int = 4,
    beta: float = 1.0,
    batch_size: int = 32768,
    seed: int = 20261301,
    device: Optional[torch.device] = None,
) -> ESComponentMatrixResult:
    """Precompute G_{kl} = E||Z_k - Z_l||_2^beta using Scrambled Sobol QMC in float64.

    Uses nested Sobol prefixes across all requested power_levels so convergence across
    2^12, 2^14, 2^16, 2^18 is evaluated consistently without redundant sampling.
    """
    if not (0.0 < beta < 2.0):
        raise ValueError(f"beta must be in (0, 2), got {beta}")
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_levels = sorted(int(p) for p in power_levels)
    max_p = p_levels[-1]
    n_total = 1 << max_p
    k_states = int(generator.n_states)
    d_y = int(generator.D_Y)
    dim_sobol = 2 * d_y + 2  # (Z1, Z2, chi2_1, chi2_2)

    # Accumulate scramble estimates at each power level
    # shape: (len(p_levels), n_scrambles, K, K)
    g_per_level = np.zeros((len(p_levels), n_scrambles, k_states, k_states), dtype=np.float64)
    level_counts = [1 << p for p in p_levels]
    level_idx_map = {cnt: idx for idx, cnt in enumerate(level_counts)}

    eps_u = 1e-12
    for s in range(n_scrambles):
        sampler = qmc.Sobol(d=dim_sobol, scramble=True, seed=int(seed) + 1009 * s)
        running_sum = np.zeros((k_states, k_states), dtype=np.float64)
        processed = 0

        # Ensure batch boundaries align with every power-of-two checkpoint
        # Use antithetic Gaussian pairing (+Z, -Z) per Sobol draw for exact unbiased variance reduction
        b_step = min(int(batch_size), level_counts[0])
        half_step = max(b_step // 2, 1)
        while processed < n_total:
            u = sampler.random(n=half_step)  # (half_step, 2*D_Y + 2) float64
            np.clip(u, eps_u, 1.0 - eps_u, out=u)
            # Antithetic pair in uniform space for Gaussian coordinates: u and (1 - u) -> +Z and -Z
            u_g1 = np.concatenate([u[:, :d_y], 1.0 - u[:, :d_y]], axis=0)
            u_g2 = np.concatenate([u[:, d_y : 2 * d_y], 1.0 - u[:, d_y : 2 * d_y]], axis=0)
            u_c1 = np.concatenate([u[:, 2 * d_y], u[:, 2 * d_y]], axis=0)
            u_c2 = np.concatenate([u[:, 2 * d_y + 1], u[:, 2 * d_y + 1]], axis=0)

            # Generate all K component draws for both independent streams
            y1_list = [
                _sample_component_from_sobol(
                    u_g1, u_c1, generator.component_means[k], generator.component_chols[k], generator.component_nus[k], dev
                )
                for k in range(k_states)
            ]
            y2_list = [
                _sample_component_from_sobol(
                    u_g2, u_c2, generator.component_means[k], generator.component_chols[k], generator.component_nus[k], dev
                )
                for k in range(k_states)
            ]

            for k in range(k_states):
                for l in range(k, k_states):
                    norms12 = torch.linalg.vector_norm(y1_list[k] - y2_list[l], dim=1)
                    if beta != 1.0:
                        norms12 = norms12.pow(beta)
                    if k == l:
                        val = float(norms12.sum().item())
                    else:
                        norms21 = torch.linalg.vector_norm(y1_list[l] - y2_list[k], dim=1)
                        if beta != 1.0:
                            norms21 = norms21.pow(beta)
                        val = 0.5 * float((norms12 + norms21).sum().item())
                    running_sum[k, l] += val
                    if k != l:
                        running_sum[l, k] += val

            processed += 2 * half_step
            if processed in level_idx_map:
                li = level_idx_map[processed]
                g_per_level[li, s] = running_sum / float(processed)

    # Final high-precision estimate at max power level
    g_final_scrambles = g_per_level[-1]  # (S, K, K)
    g_mean = np.mean(g_final_scrambles, axis=0)
    g_mean = 0.5 * (g_mean + g_mean.T)
    g_se = (
        np.std(g_final_scrambles, axis=0, ddof=1) / np.sqrt(float(n_scrambles))
        if n_scrambles > 1
        else np.zeros_like(g_mean)
    )

    # Build QMC convergence table across all power levels
    conv_rows = []
    frob_ref = max(float(np.linalg.norm(g_mean, ord="fro")), 1e-12)
    for li, p in enumerate(p_levels):
        gs = g_per_level[li]
        gm = np.mean(gs, axis=0)
        gse = np.std(gs, axis=0, ddof=1) / np.sqrt(float(n_scrambles)) if n_scrambles > 1 else np.zeros_like(gm)
        # Also compute pure-state energy distance matrix D_{kl} = G_{kl} - 0.5 G_{kk} - 0.5 G_{ll}
        diag = np.diag(gm)
        d_pure = gm - 0.5 * diag[:, None] - 0.5 * diag[None, :]
        off = d_pure[~np.eye(k_states, dtype=bool)]
        conv_rows.append(
            {
                "scenario": generator.scenario_name,
                "power_level": p,
                "n_sobol_per_scramble": 1 << p,
                "n_scrambles": n_scrambles,
                "total_qmc_samples": (1 << p) * n_scrambles,
                "max_scramble_se": float(np.max(gse)),
                "mean_scramble_se": float(np.mean(gse)),
                "rel_frob_err_vs_max": float(np.linalg.norm(gm - g_mean, ord="fro") / frob_ref),
                "pure_offdiag_es_div_min": float(np.min(off)),
                "pure_offdiag_es_div_mean": float(np.mean(off)),
                "pure_offdiag_es_div_max": float(np.max(off)),
            }
        )

    return ESComponentMatrixResult(
        G_matrix=g_mean,
        G_std_err=g_se,
        beta=float(beta),
        power_level=max_p,
        n_scrambles=int(n_scrambles),
        convergence_df=pd.DataFrame(conv_rows),
    )


def energy_score_divergence_matrix(
    q1: np.ndarray,
    q2: np.ndarray,
    G_matrix: np.ndarray,
    neg_tol: float = 1e-9,
) -> Tuple[np.ndarray, float]:
    """Compute exact mixture Energy Score divergence D_ES(P_i, P_j) = q_i^T G q_j - 0.5 q_i^T G q_i - 0.5 q_j^T G q_j.

    Returns:
        (D_matrix of shape (N1, N2), min_raw_value_before_tolerance_clean)
    """
    q1_64 = np.asarray(q1, dtype=np.float64)
    q2_64 = np.asarray(q2, dtype=np.float64)
    if q1_64.ndim == 1:
        q1_64 = q1_64[None, :]
    if q2_64.ndim == 1:
        q2_64 = q2_64[None, :]
    g = np.asarray(G_matrix, dtype=np.float64)

    cross = q1_64 @ g @ q2_64.T
    self1 = np.sum((q1_64 @ g) * q1_64, axis=1)
    self2 = np.sum((q2_64 @ g) * q2_64, axis=1)
    raw = cross - 0.5 * self1[:, None] - 0.5 * self2[None, :]

    min_raw = float(np.min(raw))
    if min_raw < -neg_tol:
        raise ValueError(
            f"ES divergence encountered significant negative value {min_raw:.3e} < -{neg_tol:.1e}. "
            "Increase QMC precision or inspect G_matrix."
        )
    cleaned = np.where(raw < 0.0, 0.0, raw)
    return cleaned, min_raw
