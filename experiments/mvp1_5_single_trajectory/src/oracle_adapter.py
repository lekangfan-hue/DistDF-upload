"""Evaluation-only Analytic Posterior Oracle adapter P(Y | X) reusing MVP-1.2 & MVP-1.3 implementations.

STRICT RULE (Section 3.3):
  - Evaluates against the observable posterior predictive distribution P(Y | X) = sum_k q_k(X) P(Y | z=k),
    NOT the unobservable parameter-conditioned P(Y | c).
  - NEVER imported or called by trainer.py, feature extraction, or hyperparameter/tau selection.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from experiments.mvp1_2_oracle_validation.src.analytic_sliced_wasserstein import (
    AnalyticSlicedWassersteinOracle,
    compute_local_distribution_analytic_sw2,
    make_quantile_grid,
)
from experiments.mvp1_2_oracle_validation.src.distance_alignment import (
    compute_topk_jaccard,
)
from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    AnalyticPosteriorModel,
)


class MVP15PosteriorOracleEvaluator:
    """Evaluation-only wrapper for AnalyticPosteriorModel and AnalyticSlicedWassersteinOracle."""

    def __init__(
        self,
        generator,
        M: int = 256,
        L: int = 1024,
        projection_seed: int = 20261201,
        bisection_iterations: int = 40,
        cdf_tolerance: float = 1.0e-7,
        chunk_size: int = 128,
    ):
        self.generator = generator
        self.M = int(M)
        self.L = int(L)
        self.posterior_model = AnalyticPosteriorModel(generator.history_model)
        self.sw2_oracle = AnalyticSlicedWassersteinOracle(
            generator=generator,
            max_projections=self.M,
            projection_seed=int(projection_seed),
            bisection_iterations=int(bisection_iterations),
            cdf_tolerance=float(cdf_tolerance),
            chunk_size=int(chunk_size),
        )
        self.u_grid = make_quantile_grid(self.L)

    def posterior_probs_and_entropy(self, histories: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute exact q_k(X) = P(z=k | X) and Shannon entropy H(q_i) = -sum_k q_ik log q_ik."""
        q = self.posterior_model.posterior_prob(histories)
        q_clip = np.clip(q, 1e-15, 1.0)
        ent = -np.sum(q_clip * np.log(q_clip), axis=1)
        norm_ent = ent / np.log(float(q.shape[1]))
        return {"q": q, "entropy": ent, "norm_entropy": norm_ent}

    def precompute_query_embedding(self, query_histories: np.ndarray, cache_key: str = "test_query"):
        return self.sw2_oracle.quantile_embedding(query_histories, M=self.M, L=self.L, cache_key=cache_key)

    def oracle_distance_matrix(
        self,
        query_histories: np.ndarray,
        ref_histories: np.ndarray,
        key_q: str,
        key_r: str,
    ) -> np.ndarray:
        return self.sw2_oracle.distance_matrix(
            query_histories, ref_histories, M=self.M, L=self.L, key1=key_q, key2=key_r
        )

    def local_sw2(
        self,
        weights: np.ndarray,
        ref_futures: np.ndarray,
        true_quantiles_nml: np.ndarray,
        device: torch.device,
    ) -> np.ndarray:
        """Compute exact Local SW2(P_hat_i, P(Y | X_i)) per query (lower is better)."""
        return compute_local_distribution_analytic_sw2(
            weights=weights,
            ref_futures=ref_futures,
            true_quantiles_nml=true_quantiles_nml,
            projections=self.sw2_oracle.get_projections(self.M),
            u_grid=self.u_grid,
            device=device,
        )


def _interp_quantile_embedding_rel_error(q_nml: np.ndarray, q_ref_nml: np.ndarray) -> float:
    """Compute relative Frobenius error of quantile embedding Q(N, M, L) interpolated onto L_ref."""
    n_q, m_c, l_c = q_nml.shape
    l_ref = q_ref_nml.shape[2]
    q_ref_sub = q_ref_nml[:, :m_c, :]
    if l_c == l_ref:
        diff = q_nml - q_ref_sub
    else:
        u_src = make_quantile_grid(l_c)
        u_dst = make_quantile_grid(l_ref)
        # Vectorized linear interpolation along last axis
        idx_hi = np.clip(np.searchsorted(u_src, u_dst, side="right"), 1, l_c - 1)
        idx_lo = idx_hi - 1
        t = (u_dst - u_src[idx_lo]) / np.maximum(u_src[idx_hi] - u_src[idx_lo], 1e-15)
        q_interp = q_nml[:, :, idx_lo] + t[None, None, :] * (q_nml[:, :, idx_hi] - q_nml[:, :, idx_lo])
        diff = q_interp - q_ref_sub
    denom = max(float(np.linalg.norm(q_ref_sub)), 1e-12)
    return float(np.linalg.norm(diff) / denom)


def run_oracle_convergence_audit(
    generator,
    X_q: np.ndarray,
    X_r: np.ndarray,
    M_grid: Sequence[int] = (128, 256, 512),
    L_grid: Sequence[int] = (512, 1024, 2048),
    ref_M: int = 512,
    ref_L: int = 2048,
    projection_seed: int = 20261201,
    bisection_iterations: int = 40,
    cdf_tolerance: float = 1.0e-7,
) -> pd.DataFrame:
    """Section 3.4 nested-projection M and quantile-grid L convergence audit.

    Computes ALL FOUR required audit metrics:
      1. Quantile embedding relative error vs reference
      2. Oracle SW2 relative Frobenius error vs reference
      3. Spearman rank correlation vs reference
      4. Top-30 neighborhood Jaccard vs reference
    """
    oracle = AnalyticSlicedWassersteinOracle(
        generator=generator,
        max_projections=max(max(M_grid), int(ref_M)),
        projection_seed=int(projection_seed),
        bisection_iterations=int(bisection_iterations),
        cdf_tolerance=float(cdf_tolerance),
    )

    t0 = time.perf_counter()
    rec_q_ref = oracle.quantile_embedding(X_q, M=int(ref_M), L=int(ref_L), cache_key="audit_q")
    _ = oracle.quantile_embedding(X_r, M=int(ref_M), L=int(ref_L), cache_key="audit_r")
    d_ref = oracle.distance_matrix(X_q, X_r, M=int(ref_M), L=int(ref_L), key1="audit_q", key2="audit_r")
    ref_sec = time.perf_counter() - t0
    frob_ref = max(float(np.linalg.norm(d_ref, ord="fro")), 1e-12)

    rows: List[Dict[str, Any]] = []

    def _record(sweep: str, M: int, L: int, rec_q, d_mat: np.ndarray, sec: float) -> None:
        q_rel = _interp_quantile_embedding_rel_error(rec_q.quantiles_nml, rec_q_ref.quantiles_nml)
        sw2_rel = float(np.linalg.norm(d_mat - d_ref, ord="fro") / frob_ref)
        rhos = [float(spearmanr(d_mat[i], d_ref[i]).statistic) for i in range(d_mat.shape[0])]
        j30 = float(np.mean(compute_topk_jaccard(d_mat, d_ref, k=30)))
        rows.append(
            {
                "scenario": generator.scenario_name,
                "sweep_type": sweep,
                "M": int(M),
                "L": int(L),
                "ref_M": int(ref_M),
                "ref_L": int(ref_L),
                "quantile_emb_rel_err": q_rel,
                "sw2_rel_err": sw2_rel,
                "spearman_vs_ref": float(np.nanmean(rhos)),
                "top30_jaccard_vs_ref": j30,
                "max_cdf_error": float(rec_q.max_cdf_error),
                "elapsed_sec": float(sec),
            }
        )

    fixed_L_for_M = 1024 if 1024 in [int(x) for x in L_grid] else int(ref_L)
    fixed_M_for_L = 256 if 256 in [int(x) for x in M_grid] else int(ref_M)

    for M in M_grid:
        t1 = time.perf_counter()
        rq = oracle.quantile_embedding(X_q, M=int(M), L=fixed_L_for_M, cache_key="audit_q")
        d_m = oracle.distance_matrix(X_q, X_r, M=int(M), L=fixed_L_for_M, key1="audit_q", key2="audit_r")
        _record(f"projection_M_at_L{fixed_L_for_M}", int(M), fixed_L_for_M, rq, d_m, time.perf_counter() - t1)

    for L in L_grid:
        t1 = time.perf_counter()
        rq = oracle.quantile_embedding(X_q, M=fixed_M_for_L, L=int(L), cache_key="audit_q")
        d_l = oracle.distance_matrix(X_q, X_r, M=fixed_M_for_L, L=int(L), key1="audit_q", key2="audit_r")
        _record(f"quantile_L_at_M{fixed_M_for_L}", fixed_M_for_L, int(L), rq, d_l, time.perf_counter() - t1)

    _record("reference", int(ref_M), int(ref_L), rec_q_ref, d_ref, ref_sec)
    return pd.DataFrame(rows)
