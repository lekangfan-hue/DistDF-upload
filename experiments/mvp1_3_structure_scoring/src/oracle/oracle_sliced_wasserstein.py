"""Analytic Sliced-Wasserstein-2 Oracle reusing MVP-1.2 validated float64 implementation."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.mvp1_2_oracle_validation.src.analytic_sliced_wasserstein import (
    AnalyticSlicedWassersteinOracle,
    compute_local_distribution_analytic_sw2,
    make_quantile_grid,
    pairwise_sw2_from_embeddings,
)
from experiments.mvp1_2_oracle_validation.src.distance_alignment import (
    compute_topk_jaccard,
)


def run_oracle_precision_sweep(
    generator,
    X_q: np.ndarray,
    X_r: np.ndarray,
    projection_counts: List[int],
    quantile_counts: List[int],
    fixed_L_for_M: int = 1024,
    fixed_M_for_L: int = 256,
    ref_M: int = 512,
    ref_L: int = 2048,
    projection_seed: int = 20261201,
    bisection_iterations: int = 40,
    cdf_tolerance: float = 1e-7,
) -> pd.DataFrame:
    """Run nested-projection M and quantile-grid L convergence check against (ref_M, ref_L)."""
    oracle = AnalyticSlicedWassersteinOracle(
        generator=generator,
        max_projections=max(max(projection_counts), ref_M),
        projection_seed=projection_seed,
        bisection_iterations=bisection_iterations,
        cdf_tolerance=cdf_tolerance,
    )

    t0 = time.perf_counter()
    rec_q_ref = oracle.quantile_embedding(X_q, M=ref_M, L=ref_L, cache_key="q")
    _ = oracle.quantile_embedding(X_r, M=ref_M, L=ref_L, cache_key="r")
    d_ref = oracle.distance_matrix(X_q, X_r, M=ref_M, L=ref_L, key1="q", key2="r")
    ref_sec = time.perf_counter() - t0
    frob_ref = max(float(np.linalg.norm(d_ref, ord="fro")), 1e-12)

    def _summarize(sweep_type: str, M: int, L: int, d_mat: np.ndarray, max_cdf_err: float, sec: float) -> Dict[str, Any]:
        rhos = [float(spearmanr(d_mat[i], d_ref[i])[0]) for i in range(d_mat.shape[0])]
        j30 = float(np.mean(compute_topk_jaccard(d_mat, d_ref, k=30)))
        rel_frob = float(np.linalg.norm(d_mat - d_ref, ord="fro") / frob_ref)
        return {
            "scenario": generator.scenario_name,
            "sweep_type": sweep_type,
            "M": int(M),
            "L": int(L),
            "ref_M": int(ref_M),
            "ref_L": int(ref_L),
            "sw2_mean": float(np.mean(d_mat)),
            "rel_frobenius_err": rel_frob,
            "spearman_vs_ref": float(np.nanmean(rhos)),
            "top30_jaccard_vs_ref": j30,
            "max_cdf_error": float(max_cdf_err),
            "elapsed_sec": float(sec),
        }

    rows: List[Dict[str, Any]] = []
    for M in projection_counts:
        t0 = time.perf_counter()
        rq = oracle.quantile_embedding(X_q, M=M, L=fixed_L_for_M, cache_key="q")
        d_m = oracle.distance_matrix(X_q, X_r, M=M, L=fixed_L_for_M, key1="q", key2="r")
        rows.append(_summarize("projection_M", M, fixed_L_for_M, d_m, rq.max_cdf_error, time.perf_counter() - t0))

    for L in quantile_counts:
        t0 = time.perf_counter()
        rq = oracle.quantile_embedding(X_q, M=fixed_M_for_L, L=L, cache_key="q")
        d_l = oracle.distance_matrix(X_q, X_r, M=fixed_M_for_L, L=L, key1="q", key2="r")
        rows.append(_summarize("quantile_L", fixed_M_for_L, L, d_l, rq.max_cdf_error, time.perf_counter() - t0))

    rows.append(_summarize("reference", ref_M, ref_L, d_ref, rec_q_ref.max_cdf_error, ref_sec))
    return pd.DataFrame(rows)


__all__ = [
    "AnalyticSlicedWassersteinOracle",
    "compute_local_distribution_analytic_sw2",
    "make_quantile_grid",
    "pairwise_sw2_from_embeddings",
    "run_oracle_precision_sweep",
]
