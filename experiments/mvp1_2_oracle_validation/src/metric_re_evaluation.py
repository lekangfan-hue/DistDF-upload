"""Phase 4 Re-evaluation of MVP-1.1's six methods using the high-precision Analytic Posterior Oracle.

Key integrity guarantees:
    1. Directly loads all 80 original saved MVP-1.1 weight checkpoints (.npz) without retraining.
    2. Reconstructs exact MVP-1.1 splits and Reference-only feature standardization.
    3. Selects temperature tau strictly on Validation Energy Score (ZERO test leakage).
    4. Evaluates Distance Spearman, Recall@{10,30,50}, Jaccard@{10,30,50}, zero-MC-noise
       Analytic Local Distribution SW2, and Effective Sample Size N_eff.
    5. Adds matched-N_eff controlled evaluation (N_eff = 100 and 300) to explicitly test
       whether ES-Metric improvements stem from genuine distance quality vs. N_eff shifts.
"""

from __future__ import annotations

import json
import logging
import resource
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from experiments.mvp1_1.src.data_generators import (
    SharedHistoryModel,
    build_calibrated_history_model,
    create_scenario_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_1.src.feature_extractor import MVP11FeatureExtractor
from experiments.mvp1_1.src.metric_methods import (
    compute_full_softmax_weights,
    compute_method_distance_matrix,
    resolve_accelerator,
    select_best_tau_on_validation,
)
from experiments.mvp1_2_oracle_validation.src.analytic_sliced_wasserstein import (
    AnalyticSlicedWassersteinOracle,
    compute_local_distribution_analytic_sw2,
    make_quantile_grid,
)
from experiments.mvp1_2_oracle_validation.src.distance_alignment import (
    compute_full_alignment_suite,
)


def load_mvp1_1_saved_weights(weights_dir: Path, scenario: str, seed: int, method: str) -> Dict[str, Any]:
    """Load exact saved MVP-1.1 .npz learned parameters (read-only)."""
    wp = weights_dir / f"{scenario}_seed{seed}_{method}.npz"
    if not wp.exists():
        raise FileNotFoundError(f"Expected MVP-1.1 weight checkpoint not found: {wp}")
    d = np.load(wp)
    return {
        "lambda_t": float(d["lambda_t"]),
        "lambda_f": float(d["lambda_f"]),
        "p_t": d["p_t"].astype(np.float64),
        "p_f": d["p_f"].astype(np.float64),
    }


def compute_matched_neff_weights(
    dist_matrix: np.ndarray,
    target_neff: float,
    n_bisect: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find per-query temperature tau_i via bisection so every query achieves exact N_eff == target_neff.

    Used strictly as a diagnostic control to isolate metric ranking quality from N_eff differences.
    """
    d = np.asarray(dist_matrix, dtype=np.float64)
    n_q, n_r = d.shape
    target = float(np.clip(target_neff, 1.5, n_r - 1.0))

    # Shift each row by its minimum distance for numerical stability
    d_shift = d - np.min(d, axis=1, keepdims=True)
    lo = np.full(n_q, 1e-4, dtype=np.float64)
    hi = np.full(n_q, 50.0, dtype=np.float64)

    for _ in range(n_bisect):
        mid = np.sqrt(lo * hi)  # geometric midpoint spans 5+ decades smoothly
        logits = -d_shift / mid[:, None]
        logits = logits - np.max(logits, axis=1, keepdims=True)
        w = np.exp(logits)
        w = w / np.sum(w, axis=1, keepdims=True)
        neff = 1.0 / np.maximum(np.sum(w ** 2, axis=1), 1e-12)
        too_small = neff < target
        lo = np.where(too_small, mid, lo)
        hi = np.where(too_small, hi, mid)

    tau_final = np.sqrt(lo * hi)
    logits = -d_shift / tau_final[:, None]
    logits = logits - np.max(logits, axis=1, keepdims=True)
    w = np.exp(logits)
    w = w / np.sum(w, axis=1, keepdims=True)
    neff = 1.0 / np.maximum(np.sum(w ** 2, axis=1), 1e-12)
    return w, neff


def reevaluate_single_seed(
    scenario: str,
    seed: int,
    cfg: Dict[str, Any],
    mvp1_1_cfg: Dict[str, Any],
    history_model: SharedHistoryModel,
    repo_root: Path,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    force: bool = False,
) -> Dict[str, Any]:
    """Re-evaluate all 6 methods for one (scenario, seed) using Analytic Posterior Oracle."""
    re_cfg = cfg["reevaluation"]
    orc_cfg = cfg["oracle"]
    M = int(re_cfg["M"])
    L = int(re_cfg["L"])
    methods = list(re_cfg["methods"])
    recall_ks = [int(k) for k in re_cfg["recall_ks"]]
    tau_candidates = [float(t) for t in re_cfg["tau_candidates"]]
    save_f32 = str(re_cfg.get("save_embedding_dtype", "float32")) == "float32"

    seed_dir = out_dir / "re_evaluation" / "seeds"
    orc_dir = out_dir / "oracle"
    dist_dir = out_dir / "distance_matrices"
    seed_dir.mkdir(parents=True, exist_ok=True)
    orc_dir.mkdir(parents=True, exist_ok=True)
    dist_dir.mkdir(parents=True, exist_ok=True)

    done_marker = seed_dir / f"{scenario}_seed{seed}_DONE.json"
    if done_marker.exists() and not force:
        logger.info("[SKIP] %s | seed=%d already re-evaluated", scenario, seed)
        with open(done_marker, "r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.perf_counter()
    logger.info("[START] Re-eval %s | seed=%d (M=%d, L=%d)", scenario, seed, M, L)

    # 1. Exact reconstruction of MVP-1.1 splits & Reference-only feature standardization
    gen = create_scenario_generator(scenario, mvp1_1_cfg["data"], history_model=history_model)
    splits = generate_mvp1_1_splits(gen, mvp1_1_cfg["data"], seed=seed)
    ref_sp = splits["reference"]
    val_sp = splits["validation"]
    test_sp = splits["test"]

    extractor = MVP11FeatureExtractor(mvp1_1_cfg["features"])
    ref_feat = extractor.fit_transform(ref_sp.histories)
    val_feat = extractor.transform(val_sp.histories)
    test_feat = extractor.transform(test_sp.histories)

    # 2. Load exact original MVP-1.1 saved weights (zero retraining!)
    mvp1_1_weights_dir = repo_root / cfg["experiment"]["mvp1_1_outputs"] / "weights" / "learned_parameters"
    mse_params = load_mvp1_1_saved_weights(mvp1_1_weights_dir, scenario, seed, "mse_metric")
    es_params = load_mvp1_1_saved_weights(mvp1_1_weights_dir, scenario, seed, "es_metric")
    learned_map = {"mse_metric": mse_params, "es_metric": es_params}

    # 3. Compute & cache Analytic Posterior Oracle Quantile Embeddings & pairwise distances
    oracle = AnalyticSlicedWassersteinOracle(
        generator=gen,
        max_projections=max(M, int(orc_cfg["reference_M"])),
        projection_seed=int(orc_cfg["random_seed"]),
        bisection_iterations=int(orc_cfg["bisection_iterations"]),
        cdf_tolerance=float(orc_cfg["cdf_tolerance"]),
        chunk_size=int(re_cfg.get("chunk_size", 128)),
    )
    t_orc0 = time.perf_counter()
    rec_ref = oracle.quantile_embedding(ref_sp.histories, M=M, L=L, cache_key="ref")
    rec_val = oracle.quantile_embedding(val_sp.histories, M=M, L=L, cache_key="val")
    rec_test = oracle.quantile_embedding(test_sp.histories, M=M, L=L, cache_key="test")
    val_oracle_dist = oracle.distance_matrix(val_sp.histories, ref_sp.histories, M=M, L=L, key1="val", key2="ref")
    test_oracle_dist = oracle.distance_matrix(test_sp.histories, ref_sp.histories, M=M, L=L, key1="test", key2="ref")
    orc_sec = time.perf_counter() - t_orc0

    # Save cached Quantile Embedding & distance matrix for seed 2036 (reusable & compact)
    if seed == int(re_cfg["seeds"][0]):
        emb_dtype = np.float32 if save_f32 else np.float64
        np.savez(
            orc_dir / f"{scenario}_seed{seed}_quantile_embeddings_M{M}_L{L}.npz",
            psi_test=rec_test.embedding.astype(emb_dtype),
            psi_ref=rec_ref.embedding.astype(emb_dtype),
            q_test=oracle.posterior_prob(test_sp.histories, cache_key="test"),
            z_test=test_sp.states,
            z_ref=ref_sp.states,
            max_cdf_error=np.array(max(rec_test.max_cdf_error, rec_ref.max_cdf_error), dtype=np.float64),
        )
        np.savez(
            dist_dir / f"{scenario}_seed{seed}_analytic_oracle_dist_M{M}_L{L}.npz",
            test_ref_dist=test_oracle_dist.astype(np.float32),
            z_test=test_sp.states,
            z_ref=ref_sp.states,
        )

    projections_m = oracle.get_projections(M)
    u_grid_l = make_quantile_grid(L)

    # 4. Evaluate all 6 methods
    seed_rows: List[Dict[str, Any]] = []
    query_rows: List[Dict[str, Any]] = []
    control_rows: List[Dict[str, Any]] = []

    for m in methods:
        val_dist = compute_method_distance_matrix(
            m, val_feat, ref_feat, learned_params=learned_map.get(m), oracle_dist_matrix=val_oracle_dist
        )
        test_dist = compute_method_distance_matrix(
            m, test_feat, ref_feat, learned_params=learned_map.get(m), oracle_dist_matrix=test_oracle_dist
        )

        # Select tau strictly on Validation Energy Score (ZERO test leakage)
        best_tau, _ = select_best_tau_on_validation(
            val_dist_matrix=val_dist,
            val_futures=val_sp.futures,
            ref_futures=ref_sp.futures,
            tau_candidates=tau_candidates,
            device=device,
            val_episode_ids=val_sp.episode_ids,
            ref_episode_ids=ref_sp.episode_ids,
        )
        weights, n_eff = compute_full_softmax_weights(
            test_dist,
            tau=best_tau,
            query_episode_ids=test_sp.episode_ids,
            ref_episode_ids=ref_sp.episode_ids,
        )

        # Alignment against Analytic Posterior Oracle distance
        align = compute_full_alignment_suite(test_dist, test_oracle_dist, ks=recall_ks)

        # Zero-MC-noise Analytic Local Distribution SW2
        local_sw2 = compute_local_distribution_analytic_sw2(
            weights=weights,
            ref_futures=ref_sp.futures,
            true_quantiles_nml=rec_test.quantiles_nml,
            projections=projections_m,
            u_grid=u_grid_l,
            device=device,
        )

        # Matched-N_eff diagnostic controls (N_eff = 100 and N_eff = 300)
        matched_sw2: Dict[int, float] = {}
        for target_n in [100, 300]:
            w_m, neff_m = compute_matched_neff_weights(test_dist, target_neff=float(target_n))
            sw2_m = compute_local_distribution_analytic_sw2(
                weights=w_m,
                ref_futures=ref_sp.futures,
                true_quantiles_nml=rec_test.quantiles_nml,
                projections=projections_m,
                u_grid=u_grid_l,
                device=device,
            )
            matched_sw2[target_n] = float(np.mean(sw2_m))
            control_rows.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "method": m,
                    "control_type": "matched_neff",
                    "control_value": float(target_n),
                    "actual_neff_mean": float(np.mean(neff_m)),
                    "local_sw2": float(np.mean(sw2_m)),
                }
            )

        seed_rows.append(
            {
                "scenario": scenario,
                "seed": seed,
                "method": m,
                "M": M,
                "L": L,
                "weight_source": "mvp1_1_saved_npz" if m in learned_map else "deterministic_or_analytic",
                "selected_tau": best_tau,
                "local_sw2": float(np.mean(local_sw2)),
                "local_sw2_std_queries": float(np.std(local_sw2)),
                "local_sw2_matched_neff100": matched_sw2[100],
                "local_sw2_matched_neff300": matched_sw2[300],
                "distance_spearman": float(np.mean(align["distance_spearman"])),
                "recall_at_10": float(np.mean(align["recall_at_10"])),
                "recall_at_30": float(np.mean(align["recall_at_30"])),
                "recall_at_50": float(np.mean(align["recall_at_50"])),
                "jaccard_at_10": float(np.mean(align["jaccard_at_10"])),
                "jaccard_at_30": float(np.mean(align["jaccard_at_30"])),
                "jaccard_at_50": float(np.mean(align["jaccard_at_50"])),
                "n_eff_mean": float(np.mean(n_eff)),
                "n_eff_std": float(np.std(n_eff)),
                "oracle_max_cdf_err": float(max(rec_test.max_cdf_error, rec_ref.max_cdf_error)),
            }
        )

        for qi in range(len(test_sp)):
            query_rows.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "query_idx": qi,
                    "true_state": int(test_sp.states[qi]),
                    "method": m,
                    "local_sw2": float(local_sw2[qi]),
                    "distance_spearman": float(align["distance_spearman"][qi]),
                    "recall_at_30": float(align["recall_at_30"][qi]),
                    "jaccard_at_30": float(align["jaccard_at_30"][qi]),
                    "n_eff": float(n_eff[qi]),
                }
            )

    pd.DataFrame(seed_rows).to_csv(seed_dir / f"{scenario}_seed{seed}_per_seed.csv", index=False)
    pd.DataFrame(query_rows).to_csv(seed_dir / f"{scenario}_seed{seed}_per_query.csv", index=False)
    pd.DataFrame(control_rows).to_csv(seed_dir / f"{scenario}_seed{seed}_neff_control.csv", index=False)

    elapsed = time.perf_counter() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    sw2_m = {r["method"]: r["local_sw2"] for r in seed_rows}
    sp_m = {r["method"]: r["distance_spearman"] for r in seed_rows}
    meta = {
        "scenario": scenario,
        "seed": seed,
        "M": M,
        "L": L,
        "oracle_sec": round(orc_sec, 2),
        "total_sec": round(elapsed, 2),
        "peak_rss_mb": round(rss_mb, 1),
        "max_cdf_error": float(max(rec_test.max_cdf_error, rec_ref.max_cdf_error)),
        "local_sw2": sw2_m,
        "distance_spearman": sp_m,
    }
    with open(done_marker, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info(
        "[DONE]  %s | seed=%d | %.1fs (orc=%.1fs) | SW2(C=%.3f, MSE=%.3f, ES=%.3f, O=%.3f) | Sp(C=%.3f, MSE=%.3f, ES=%.3f)",
        scenario,
        seed,
        elapsed,
        orc_sec,
        sw2_m["concat_euclidean"],
        sw2_m["mse_metric"],
        sw2_m["es_metric"],
        sw2_m["posterior_oracle"],
        sp_m["concat_euclidean"],
        sp_m["mse_metric"],
        sp_m["es_metric"],
    )
    return meta


def aggregate_reeval_outputs(out_dir: Path) -> None:
    seed_dir = out_dir / "re_evaluation" / "seeds"
    re_dir = out_dir / "re_evaluation"
    for suffix, target in [
        ("_per_seed.csv", "reeval_per_seed.csv"),
        ("_per_query.csv", "reeval_per_query.csv"),
        ("_neff_control.csv", "reeval_neff_control.csv"),
    ]:
        files = sorted(seed_dir.glob(f"*{suffix}"))
        if files:
            df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
            df.to_csv(re_dir / target, index=False)
