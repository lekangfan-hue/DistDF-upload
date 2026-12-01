"""Numerical accuracy checks: Cholesky consistency, float32 error, tail inversion, and scenario checks."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from experiments.mvp1_1.src.data_generators import BaseScenarioGenerator
from experiments.mvp1_2_oracle_validation.src.analytic_sliced_wasserstein import (
    AnalyticSlicedWassersteinOracle,
    compute_local_distribution_analytic_sw2,
    make_quantile_grid,
    pairwise_sw2_from_embeddings,
)
from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    AnalyticPosteriorModel,
    projected_mixture_cdf,
)
from experiments.mvp1_2_oracle_validation.src.posterior_quantile import (
    invert_projected_mixture_quantiles,
)


def verify_posterior_vs_mvp1_1(X: np.ndarray, generator: BaseScenarioGenerator) -> Dict[str, float]:
    """Compare float64 Cholesky posterior_prob against MVP-1.1 SharedHistoryModel.posterior_prob."""
    analytic = AnalyticPosteriorModel(generator.history_model)
    q_new = analytic.posterior_prob(X)
    q_old = generator.history_model.posterior_prob(X)
    abs_diff = np.abs(q_new - q_old)
    return {
        "max_abs_diff": float(np.max(abs_diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "max_row_sum_err": float(np.max(np.abs(np.sum(q_new, axis=1) - 1.0))),
    }


def verify_float32_embedding_error(psi_f64: np.ndarray) -> Dict[str, float]:
    """Verify distance distortion when saving float64 Quantile Embedding as float32."""
    psi_f32 = psi_f64.astype(np.float32)
    d64 = pairwise_sw2_from_embeddings(psi_f64, psi_f64)
    d32 = pairwise_sw2_from_embeddings(psi_f32.astype(np.float64), psi_f32.astype(np.float64))
    diff = np.abs(d64 - d32)
    rel_frob = float(np.linalg.norm(d64 - d32, ord="fro") / max(float(np.linalg.norm(d64, ord="fro")), 1e-12))
    return {
        "max_abs_dist_err": float(np.max(diff)),
        "mean_abs_dist_err": float(np.mean(diff)),
        "rel_frobenius_err": rel_frob,
    }


def verify_tail_inversion_accuracy(
    oracle: AnalyticSlicedWassersteinOracle,
    X: np.ndarray,
    M: int,
    tail_probs: Sequence[float] = (0.01, 0.05, 0.95, 0.99),
) -> Dict[str, Any]:
    """Check exact CDF inversion error at extreme tail probabilities."""
    q = oracle.posterior_prob(X)
    pp = oracle.get_projected_params(M)
    u_tail = np.asarray(tail_probs, dtype=np.float64)
    inv = invert_projected_mixture_quantiles(
        posterior_weights=q,
        proj_params=pp,
        u_grid=u_tail,
        n_iterations=oracle.bisection_iterations,
        cdf_tolerance=oracle.cdf_tolerance,
        use_scale_factorization=True,
    )
    # Re-evaluate CDF independently via public projected_mixture_cdf API
    cdf_eval = projected_mixture_cdf(inv.quantiles, q, oracle.get_projections(M), pp)
    resid = np.abs(cdf_eval - u_tail[None, None, :])
    per_prob = {f"max_err_u{p:.2f}": float(np.max(resid[:, :, i])) for i, p in enumerate(u_tail)}
    return {
        "max_tail_cdf_error": float(np.max(resid)),
        "mean_tail_cdf_error": float(np.mean(resid)),
        "iterations_used": int(inv.iterations_used),
        **per_prob,
    }


def verify_cpu_gpu_local_sw2_equivalence(
    weights: np.ndarray,
    ref_futures: np.ndarray,
    true_quantiles_nml: np.ndarray,
    projections: np.ndarray,
    u_grid: np.ndarray,
) -> Dict[str, float]:
    """Verify float64 CPU vs GPU consistency for local_distribution_analytic_sw2."""
    cpu_val = compute_local_distribution_analytic_sw2(
        weights, ref_futures, true_quantiles_nml, projections, u_grid, device=torch.device("cpu")
    )
    if not torch.cuda.is_available():
        return {"cuda_available": 0.0, "max_abs_diff": 0.0}
    gpu_val = compute_local_distribution_analytic_sw2(
        weights, ref_futures, true_quantiles_nml, projections, u_grid, device=torch.device("cuda:0")
    )
    return {
        "cuda_available": 1.0,
        "max_abs_diff": float(np.max(np.abs(cpu_val - gpu_val))),
        "mean_abs_diff": float(np.mean(np.abs(cpu_val - gpu_val))),
    }


def verify_scenario_oracle_correctness(
    generator: BaseScenarioGenerator,
    oracle: AnalyticSlicedWassersteinOracle,
    X_sample: np.ndarray,
    states_sample: np.ndarray,
    M: int = 128,
    L: int = 256,
) -> Dict[str, Any]:
    """Run Section 9 scenario-specific Oracle correctness & identifiability checks."""
    k_states = generator.n_states
    eye_q = np.eye(k_states, dtype=np.float64)
    pp = oracle.get_projected_params(M)
    u_grid = make_quantile_grid(L)

    # Pure component distributions P(Y | z=k)
    inv_pure = invert_projected_mixture_quantiles(
        eye_q, pp, u_grid, n_iterations=oracle.bisection_iterations, cdf_tolerance=oracle.cdf_tolerance
    )
    psi_pure = inv_pure.quantiles.reshape(k_states, M * L) / np.sqrt(float(M * L))
    pure_dist = pairwise_sw2_from_embeddings(psi_pure, psi_pure)

    off_diag = pure_dist[~np.eye(k_states, dtype=bool)]
    diag = np.diag(pure_dist)

    # Posterior mixtures on real histories X_sample
    rec_x = oracle.quantile_embedding(X_sample, M=M, L=L)
    post_dist = pairwise_sw2_from_embeddings(rec_x.embedding, rec_x.embedding)

    same_mask = (states_sample[:, None] == states_sample[None, :]) & (~np.eye(len(states_sample), dtype=bool))
    diff_mask = states_sample[:, None] != states_sample[None, :]
    within_mean = float(np.mean(post_dist[same_mask]))
    between_mean = float(np.mean(post_dist[diff_mask]))

    # Compare posterior mixture P(Y | X) against single-state P(Y | z_true)
    q_post = oracle.posterior_prob(X_sample)
    psi_single = psi_pure[states_sample]
    mix_vs_single = np.linalg.norm(rec_x.embedding - psi_single, axis=1)

    res: Dict[str, Any] = {
        "scenario": generator.scenario_name,
        "M": M,
        "L": L,
        "pure_diag_max": float(np.max(diag)),
        "pure_offdiag_min": float(np.min(off_diag)),
        "pure_offdiag_mean": float(np.mean(off_diag)),
        "pure_offdiag_max": float(np.max(off_diag)),
        "within_state_post_sw2_mean": within_mean,
        "between_state_post_sw2_mean": between_mean,
        "separation_ratio_between_over_within": float(between_mean / max(within_mean, 1e-12)),
        "posterior_vs_single_state_sw2_mean": float(np.mean(mix_vs_single)),
        "max_cdf_error": float(rec_x.max_cdf_error),
        "pure_state_distance_matrix": pure_dist.tolist(),
    }

    if generator.scenario_name == "scenario_c_correlation":
        # Check lag correlations R(rho) = rho^{|i-j|}
        res["rhos"] = [float(r) for r in generator.rhos]
        res["lag1_corrs"] = [float(generator.component_covs[k][0, generator.C_Y]) for k in range(k_states)]
        res["marginal_var_max_err"] = float(
            max(np.max(np.abs(np.diag(generator.component_covs[k]) - 1.0)) for k in range(k_states))
        )
    elif generator.scenario_name == "scenario_d_tails":
        # Check exact covariance identity & 0.99 tail quantile ordering across nu
        res["cov_max_diff_across_states"] = float(
            max(np.max(np.abs(generator.component_covs[k] - generator.component_covs[0])) for k in range(k_states))
        )
        inv_tail = invert_projected_mixture_quantiles(
            eye_q, pp, np.array([0.01, 0.05, 0.95, 0.99]), n_iterations=oracle.bisection_iterations, cdf_tolerance=oracle.cdf_tolerance
        )
        res["mean_proj_q99_by_state"] = [float(np.mean(inv_tail.quantiles[k, :, 3])) for k in range(k_states)]
        res["mean_proj_q95_by_state"] = [float(np.mean(inv_tail.quantiles[k, :, 2])) for k in range(k_states)]

    return res
