"""Phase 4: Comprehensive Metric & Local Conditional Distribution Evaluation + Matched-ESS
across all 8 primary methods (M0..M7) + Mean-only-Control + Posterior Oracle* over 10 seeds.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_3_structure_scoring/scripts/run_metric_evaluation.py
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.feature_extractor import MVP11FeatureExtractor
from experiments.mvp1_3_structure_scoring.scripts.run_score_diagnostics import (
    load_cached_engine,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.distribution_evaluation import (
    evaluate_local_distribution_suite,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.local_distribution import (
    compute_full_softmax_weights,
    compute_matched_neff_weights,
    select_best_tau_on_validation,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.neighbor_evaluation import (
    compute_full_alignment_suite,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.statistical_tests import (
    run_mvp1_3_statistical_analysis,
)
from experiments.mvp1_3_structure_scoring.src.metric.metric_evaluation import (
    compute_mvp1_3_distance_matrix,
)
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_sliced_wasserstein import (
    AnalyticSlicedWassersteinOracle,
    make_quantile_grid,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior import AnalyticPosteriorModel
from experiments.mvp1_3_structure_scoring.src.utils.hashing import run_git_cmd
from experiments.mvp1_3_structure_scoring.src.utils.reproducibility import (
    load_mvp1_3_configs,
    resolve_device,
    setup_logger,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all 8 DCLF-MVP-1.3 methods across 10 seeds")
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-stats", action="store_true")
    args = parser.parse_args()

    mod_root = REPO_ROOT / "experiments" / "mvp1_3_structure_scoring"
    cfgs = load_mvp1_3_configs(mod_root / "config")
    exp_cfg = cfgs["experiment"]["experiment"]
    eval_cfg = cfgs["experiment"]["evaluation"]
    orc_cfg = cfgs["oracle"]["oracle"]
    score_cfg = cfgs["scoring"]["scoring"]
    metric_cfg = cfgs["metric"]["metric"]

    with open(REPO_ROOT / exp_cfg["mvp1_1_config"], "r", encoding="utf-8") as f:
        mvp1_1_cfg = yaml.safe_load(f)

    out_dir = REPO_ROOT / exp_cfg["output_dir"]
    oracle_dir = out_dir / "oracle"
    ckpt_dir = out_dir / "metric_training" / "checkpoints"
    eval_dir = out_dir / "metric_evaluation"
    seed_dir = eval_dir / "seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    mvp1_1_weights_dir = REPO_ROOT / exp_cfg["mvp1_1_outputs"] / "weights" / "learned_parameters"

    logger = setup_logger("mvp1_3_eval", out_dir / "logs" / "metric_evaluation.log")
    device = resolve_device(prefer_gpu=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "CPU"

    scenarios = args.scenarios if args.scenarios else list(exp_cfg["scenarios"])
    seeds = args.seeds if args.seeds else [int(s) for s in exp_cfg["seeds"]]
    all_methods = (
        list(metric_cfg["methods"])
        + list(metric_cfg.get("auxiliary_controls", []))
        + ["posterior_oracle"]
    )
    use_stft = bool(metric_cfg["architecture"].get("use_stft_features", True))
    M_eval = int(eval_cfg["eval_sw2_M"])
    L_eval = int(eval_cfg["eval_sw2_L"])
    top_ks = [int(k) for k in eval_cfg["top_k"]]
    matched_neffs = [int(n) for n in eval_cfg["matched_neff"]]
    tau_candidates = [float(t) for t in eval_cfg["tau_candidates"]]

    logger.info("=" * 74)
    logger.info("DCLF-MVP-1.3 Phase 4 Metric Evaluation | Device=%s (%s) | M=%d, L=%d", device, gpu_name, M_eval, L_eval)
    logger.info("Scenarios=%s | Seeds=%s | Methods=%s", scenarios, seeds, all_methods)
    logger.info("=" * 74)

    hm = build_calibrated_history_model(mvp1_1_cfg["data"])
    post_model = AnalyticPosteriorModel(hm)
    u_grid = make_quantile_grid(L_eval)

    t_all = time.perf_counter()
    for sc in scenarios:
        gen = create_mvp1_3_generator(sc, mvp1_1_cfg["data"], hm)
        engine = load_cached_engine(gen, score_cfg, oracle_dir, device)

        for seed in seeds:
            done_marker = seed_dir / f"{sc}_seed{seed}_DONE.json"
            if done_marker.exists() and not args.force:
                logger.info("[SKIP] %s | seed=%d already evaluated", sc, seed)
                continue

            t0 = time.perf_counter()
            splits = generate_mvp1_1_splits(gen, mvp1_1_cfg["data"], seed=seed)
            ref_sp = splits["reference"]
            val_sp = splits["validation"]
            test_sp = splits["test"]

            extractor = MVP11FeatureExtractor(mvp1_1_cfg["features"])
            ref_feat = extractor.fit_transform(ref_sp.histories)
            val_feat = extractor.transform(val_sp.histories)
            test_feat = extractor.transform(test_sp.histories)

            # High-precision Analytic Posterior Oracle embeddings & distances (M=256, L=1024)
            t_o = time.perf_counter()
            oracle = AnalyticSlicedWassersteinOracle(
                generator=gen,
                max_projections=M_eval,
                projection_seed=int(orc_cfg["random_seed"]),
                bisection_iterations=int(orc_cfg["bisection_iterations"]),
                cdf_tolerance=float(orc_cfg["cdf_tolerance"]),
                chunk_size=int(orc_cfg.get("chunk_size", 128)),
            )
            _ = oracle.quantile_embedding(ref_sp.histories, M=M_eval, L=L_eval, cache_key="ref")
            _ = oracle.quantile_embedding(val_sp.histories, M=M_eval, L=L_eval, cache_key="val")
            rec_test = oracle.quantile_embedding(test_sp.histories, M=M_eval, L=L_eval, cache_key="test")
            val_oracle_dist = oracle.distance_matrix(val_sp.histories, ref_sp.histories, M=M_eval, L=L_eval, key1="val", key2="ref")
            test_oracle_dist = oracle.distance_matrix(test_sp.histories, ref_sp.histories, M=M_eval, L=L_eval, key1="test", key2="ref")
            q_test = post_model.posterior_prob(test_sp.histories)
            projections_m = oracle.get_projections(M_eval)
            orc_sec = time.perf_counter() - t_o

            seed_rows: List[Dict[str, Any]] = []
            query_rows: List[Dict[str, Any]] = []

            for m in all_methods:
                val_dist = compute_mvp1_3_distance_matrix(
                    m, val_feat, ref_feat, val_oracle_dist, mvp1_1_weights_dir, ckpt_dir, sc, seed, use_stft, device
                )
                test_dist = compute_mvp1_3_distance_matrix(
                    m, test_feat, ref_feat, test_oracle_dist, mvp1_1_weights_dir, ckpt_dir, sc, seed, use_stft, device
                )

                # Select temperature tau strictly on Validation Energy Score (ZERO test leakage)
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

                align = compute_full_alignment_suite(test_dist, test_oracle_dist, ks=top_ks)
                dist_eval = evaluate_local_distribution_suite(
                    weights=weights,
                    ref_futures=ref_sp.futures,
                    test_futures=test_sp.futures,
                    true_posteriors=q_test,
                    true_proj_quantiles_nml=rec_test.quantiles_nml,
                    projections=projections_m,
                    u_grid=u_grid,
                    generator=gen,
                    vs_pairs=engine.vs_pairs,
                    vs_comp_moments=engine.vs_comp_moments,
                    tw_quad=engine.tw_quad,
                    marg_params=engine.marg_params,
                    device=device,
                    compute_downstream_intervals=True,
                )

                # Matched-ESS diagnostic controls (N_eff in {100, 300})
                matched_vals: Dict[str, float] = {}
                for target_n in matched_neffs:
                    w_m, _ = compute_matched_neff_weights(test_dist, target_neff=float(target_n))
                    meval = evaluate_local_distribution_suite(
                        weights=w_m,
                        ref_futures=ref_sp.futures,
                        test_futures=test_sp.futures,
                        true_posteriors=q_test,
                        true_proj_quantiles_nml=rec_test.quantiles_nml,
                        projections=projections_m,
                        u_grid=u_grid,
                        generator=gen,
                        vs_pairs=engine.vs_pairs,
                        vs_comp_moments=engine.vs_comp_moments,
                        tw_quad=engine.tw_quad,
                        marg_params=engine.marg_params,
                        device=device,
                        compute_downstream_intervals=False,
                    )
                    matched_vals[f"local_sw2_neff{target_n}"] = float(np.mean(meval["local_sw2"]))
                    matched_vals[f"local_vs_neff{target_n}"] = float(np.mean(meval["local_variogram_score"]))
                    matched_vals[f"local_tw_neff{target_n}"] = float(np.mean(meval["local_tail_crps"]))

                row = {
                    "scenario": sc,
                    "seed": seed,
                    "method": m,
                    "M": M_eval,
                    "L": L_eval,
                    "selected_tau": best_tau,
                    "distance_spearman": float(np.mean(align["distance_spearman"])),
                    "recall_at_10": float(np.mean(align["recall_at_10"])),
                    "recall_at_30": float(np.mean(align["recall_at_30"])),
                    "recall_at_50": float(np.mean(align["recall_at_50"])),
                    "jaccard_at_10": float(np.mean(align["jaccard_at_10"])),
                    "jaccard_at_30": float(np.mean(align["jaccard_at_30"])),
                    "jaccard_at_50": float(np.mean(align["jaccard_at_50"])),
                    "n_eff_mean": float(np.mean(n_eff)),
                    "n_eff_std": float(np.std(n_eff)),
                    **{k: float(np.mean(v)) for k, v in dist_eval.items()},
                    **matched_vals,
                }
                seed_rows.append(row)

                for qi in range(len(test_sp)):
                    query_rows.append(
                        {
                            "scenario": sc,
                            "seed": seed,
                            "query_idx": qi,
                            "true_state": int(test_sp.states[qi]),
                            "method": m,
                            "distance_spearman": float(align["distance_spearman"][qi]),
                            "recall_at_30": float(align["recall_at_30"][qi]),
                            "local_sw2": float(dist_eval["local_sw2"][qi]),
                            "local_variogram_score": float(dist_eval["local_variogram_score"][qi]),
                            "local_tail_crps": float(dist_eval["local_tail_crps"][qi]),
                            "n_eff": float(n_eff[qi]),
                        }
                    )

            pd.DataFrame(seed_rows).to_csv(seed_dir / f"{sc}_seed{seed}_per_seed.csv", index=False)
            pd.DataFrame(query_rows).to_csv(seed_dir / f"{sc}_seed{seed}_per_query.csv", index=False)

            sw2_map = {r["method"]: r["local_sw2"] for r in seed_rows}
            sp_map = {r["method"]: r["distance_spearman"] for r in seed_rows}
            elapsed = time.perf_counter() - t0
            with open(done_marker, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "scenario": sc,
                        "seed": seed,
                        "oracle_sec": round(orc_sec, 2),
                        "total_sec": round(elapsed, 2),
                        "local_sw2": sw2_map,
                        "distance_spearman": sp_map,
                    },
                    f,
                    indent=2,
                )
            logger.info(
                "[EVAL DONE] %s | seed=%d | %.1fs (orc=%.1fs) | Sp(ES=%.3f, VS=%.3f, TW=%.3f, FCDM=%.3f) | SW2(ES=%.3f, FCDM=%.3f, O=%.3f)",
                sc,
                seed,
                elapsed,
                orc_sec,
                sp_map["es_metric"],
                sp_map["vs_metric"],
                sp_map["tw_metric"],
                sp_map["fcdm"],
                sw2_map["es_metric"],
                sw2_map["fcdm"],
                sw2_map["posterior_oracle"],
            )

    # Aggregate all seed CSVs
    ps_files = sorted(seed_dir.glob("*_per_seed.csv"))
    pq_files = sorted(seed_dir.glob("*_per_query.csv"))
    if ps_files:
        pd.concat([pd.read_csv(p) for p in ps_files], ignore_index=True).to_csv(eval_dir / "eval_per_seed.csv", index=False)
    if pq_files:
        pd.concat([pd.read_csv(p) for p in pq_files], ignore_index=True).to_csv(eval_dir / "eval_per_query.csv", index=False)
    logger.info("Aggregated eval_per_seed.csv (%d files) and eval_per_query.csv", len(ps_files))

    if not args.skip_stats:
        t_st = time.perf_counter()
        stats = run_mvp1_3_statistical_analysis(cfgs["experiment"], out_dir)
        logger.info(
            "Statistical analysis completed in %.1fs (%d summary rows, %d paired rows)",
            time.perf_counter() - t_st,
            len(stats["summary"]),
            len(stats["paired_tests"]),
        )

    total_sec = time.perf_counter() - t_all
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    with open(out_dir / "logs" / "evaluation_manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "stage": "Phase 4 Metric Evaluation",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": run_git_cmd(REPO_ROOT, ["rev-parse", "HEAD"]),
                "M_eval": M_eval,
                "L_eval": L_eval,
                "total_elapsed_sec": round(total_sec, 2),
                "peak_rss_mb": round(peak_rss_mb, 1),
                "peak_gpu_mb": round(peak_gpu_mb, 2),
            },
            f,
            indent=2,
        )
    logger.info("Phase 4 Evaluation finished in %.1fs | Peak RSS=%.1fMB | Peak GPU=%.1fMB", total_sec, peak_rss_mb, peak_gpu_mb)


if __name__ == "__main__":
    main()
