"""Phase 3 Oracle numerical convergence study (projection count M and quantile grid L)."""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.mvp1_1.src.data_generators import (
    SharedHistoryModel,
    create_scenario_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_2_oracle_validation.src.analytic_sliced_wasserstein import (
    AnalyticSlicedWassersteinOracle,
)
from experiments.mvp1_2_oracle_validation.src.distance_alignment import (
    compute_topk_jaccard,
)
from experiments.mvp1_2_oracle_validation.src.numerical_validation import (
    verify_float32_embedding_error,
    verify_posterior_vs_mvp1_1,
    verify_scenario_oracle_correctness,
    verify_tail_inversion_accuracy,
)


def _compare_distance_matrices(d_test: np.ndarray, d_ref: np.ndarray) -> Dict[str, float]:
    """Compare distance matrix d_test against high-precision reference d_ref."""
    n_q = d_test.shape[0]
    spearmans = []
    for i in range(n_q):
        rho, _ = spearmanr(d_test[i], d_ref[i])
        spearmans.append(0.0 if np.isnan(rho) else float(rho))

    j10 = compute_topk_jaccard(d_test, d_ref, k=10)
    j30 = compute_topk_jaccard(d_test, d_ref, k=30)
    frob_ref = max(float(np.linalg.norm(d_ref, ord="fro")), 1e-12)
    rel_frob = float(np.linalg.norm(d_test - d_ref, ord="fro") / frob_ref)
    abs_diff = np.abs(d_test - d_ref)

    return {
        "sw2_mean": float(np.mean(d_test)),
        "sw2_std": float(np.std(d_test)),
        "mean_abs_diff_vs_ref": float(np.mean(abs_diff)),
        "max_abs_diff_vs_ref": float(np.max(abs_diff)),
        "rel_frobenius_err": rel_frob,
        "spearman_vs_ref": float(np.mean(spearmans)),
        "top10_jaccard_vs_ref": float(np.mean(j10)),
        "top30_jaccard_vs_ref": float(np.mean(j30)),
    }


def run_oracle_convergence_study(
    cfg: Dict[str, Any],
    mvp1_1_cfg: Dict[str, Any],
    history_model: SharedHistoryModel,
    out_dir: Path,
) -> Dict[str, Any]:
    """Run Group A (projection M) and Group B (quantile L) convergence studies vs (M=256, L=512)."""
    orc_cfg = cfg["oracle"]
    proj_counts = [int(x) for x in orc_cfg["projection_counts"]]
    quant_counts = [int(x) for x in orc_cfg["quantile_counts"]]
    fixed_L = int(orc_cfg.get("projection_conv_fixed_L", 128))
    fixed_M = int(orc_cfg.get("quantile_conv_fixed_M", 64))
    ref_M = int(orc_cfg.get("reference_M", 256))
    ref_L = int(orc_cfg.get("reference_L", 512))
    n_q = int(orc_cfg.get("query_subset_size", 64))
    n_r = int(orc_cfg.get("reference_subset_size", 128))
    conv_seed = int(orc_cfg.get("convergence_seed", 2036))
    proj_seed = int(orc_cfg.get("random_seed", 20261201))
    bisect_iters = int(orc_cfg.get("bisection_iterations", 40))
    cdf_tol = float(orc_cfg.get("cdf_tolerance", 1e-7))
    tail_probs = [float(x) for x in orc_cfg.get("tail_check_quantiles", [0.01, 0.05, 0.95, 0.99])]

    conv_dir = out_dir / "convergence"
    orc_dir = out_dir / "oracle"
    conv_dir.mkdir(parents=True, exist_ok=True)
    orc_dir.mkdir(parents=True, exist_ok=True)

    proj_rows: List[Dict[str, Any]] = []
    quant_rows: List[Dict[str, Any]] = []
    correctness_records: Dict[str, Any] = {}
    tail_records: List[Dict[str, Any]] = []
    f32_records: List[Dict[str, Any]] = []
    post_consistency_records: List[Dict[str, Any]] = []

    for sc in orc_cfg["scenarios"]:
        gen = create_scenario_generator(sc, mvp1_1_cfg["data"], history_model=history_model)
        splits = generate_mvp1_1_splits(gen, mvp1_1_cfg["data"], seed=conv_seed)
        X_q = splits["test"].histories[:n_q]
        z_q = splits["test"].states[:n_q]
        X_r = splits["reference"].histories[:n_r]

        # Cross-check posterior consistency with MVP-1.1
        pc = verify_posterior_vs_mvp1_1(X_q, gen)
        post_consistency_records.append({"scenario": sc, **pc})

        oracle = AnalyticSlicedWassersteinOracle(
            generator=gen,
            max_projections=max(max(proj_counts), ref_M),
            projection_seed=proj_seed,
            bisection_iterations=bisect_iters,
            cdf_tolerance=cdf_tol,
        )

        # High-precision reference (M=256, L=512)
        t_ref0 = time.perf_counter()
        rec_q_ref = oracle.quantile_embedding(X_q, M=ref_M, L=ref_L, cache_key="q")
        rec_r_ref = oracle.quantile_embedding(X_r, M=ref_M, L=ref_L, cache_key="r")
        d_ref = oracle.distance_matrix(X_q, X_r, M=ref_M, L=ref_L, key1="q", key2="r")
        ref_sec = time.perf_counter() - t_ref0

        # Save high-precision reference distance matrix & within/between data for plotting
        np.savez(
            orc_dir / f"{sc}_convergence_ref_M{ref_M}_L{ref_L}.npz",
            d_ref=d_ref,
            z_q=z_q,
            z_r=splits["reference"].states[:n_r],
            q_post=oracle.posterior_prob(X_q, cache_key="q"),
        )

        # Float32 storage conversion audit
        f32_err = verify_float32_embedding_error(rec_q_ref.embedding)
        f32_records.append({"scenario": sc, "M": ref_M, "L": ref_L, **f32_err})

        # Scenario correctness checks (Section 9)
        corr_info = verify_scenario_oracle_correctness(gen, oracle, X_q, z_q, M=128, L=256)
        correctness_records[sc] = corr_info

        # Tail inversion check at [0.01, 0.05, 0.95, 0.99]
        tail_info = verify_tail_inversion_accuracy(oracle, X_q, M=64, tail_probs=tail_probs)
        tail_records.append({"scenario": sc, **tail_info})

        # Group A: Projection convergence (fixed L=128, varying M)
        for m_val in proj_counts:
            t0 = time.perf_counter()
            rec_q = oracle.quantile_embedding(X_q, M=m_val, L=fixed_L, cache_key="q")
            d_m = oracle.distance_matrix(X_q, X_r, M=m_val, L=fixed_L, key1="q", key2="r")
            elapsed = time.perf_counter() - t0
            metrics = _compare_distance_matrices(d_m, d_ref)
            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            proj_rows.append(
                {
                    "scenario": sc,
                    "M": m_val,
                    "L": fixed_L,
                    "ref_M": ref_M,
                    "ref_L": ref_L,
                    "max_cdf_error": rec_q.max_cdf_error,
                    "elapsed_sec": elapsed,
                    "peak_rss_mb": rss_mb,
                    **metrics,
                }
            )

        # Group B: Quantile grid convergence (fixed M=64, varying L)
        for l_val in quant_counts:
            t0 = time.perf_counter()
            rec_q = oracle.quantile_embedding(X_q, M=fixed_M, L=l_val, cache_key="q")
            d_l = oracle.distance_matrix(X_q, X_r, M=fixed_M, L=l_val, key1="q", key2="r")
            elapsed = time.perf_counter() - t0
            metrics = _compare_distance_matrices(d_l, d_ref)
            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            quant_rows.append(
                {
                    "scenario": sc,
                    "M": fixed_M,
                    "L": l_val,
                    "ref_M": ref_M,
                    "ref_L": ref_L,
                    "max_cdf_error": rec_q.max_cdf_error,
                    "elapsed_sec": elapsed,
                    "peak_rss_mb": rss_mb,
                    **metrics,
                }
            )

        # Also record the (ref_M, ref_L) timing row
        proj_rows.append(
            {
                "scenario": sc,
                "M": ref_M,
                "L": ref_L,
                "ref_M": ref_M,
                "ref_L": ref_L,
                "max_cdf_error": rec_q_ref.max_cdf_error,
                "elapsed_sec": ref_sec,
                "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                "sw2_mean": float(np.mean(d_ref)),
                "sw2_std": float(np.std(d_ref)),
                "mean_abs_diff_vs_ref": 0.0,
                "max_abs_diff_vs_ref": 0.0,
                "rel_frobenius_err": 0.0,
                "spearman_vs_ref": 1.0,
                "top10_jaccard_vs_ref": 1.0,
                "top30_jaccard_vs_ref": 1.0,
            }
        )

    proj_df = pd.DataFrame(proj_rows)
    quant_df = pd.DataFrame(quant_rows)
    tail_df = pd.DataFrame(tail_records)
    f32_df = pd.DataFrame(f32_records)
    pc_df = pd.DataFrame(post_consistency_records)

    proj_df.to_csv(conv_dir / "projection_convergence.csv", index=False)
    quant_df.to_csv(conv_dir / "quantile_convergence.csv", index=False)
    tail_df.to_csv(conv_dir / "tail_inversion_check.csv", index=False)
    f32_df.to_csv(conv_dir / "float32_conversion_error.csv", index=False)
    pc_df.to_csv(conv_dir / "posterior_consistency_vs_mvp1_1.csv", index=False)

    with open(conv_dir / "scenario_correctness.json", "w", encoding="utf-8") as f:
        json.dump(correctness_records, f, indent=2)

    return {
        "projection_convergence": proj_df,
        "quantile_convergence": quant_df,
        "tail_inversion": tail_df,
        "float32_error": f32_df,
        "posterior_consistency": pc_df,
        "scenario_correctness": correctness_records,
    }
