"""Phase 5: Reference Library Sample Efficiency Study across N_ref in {150, 300, 600, 1200}.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_3_structure_scoring/scripts/run_sample_efficiency.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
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
    select_best_tau_on_validation,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.neighbor_evaluation import (
    compute_distance_spearman,
    compute_topk_recall,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.sample_efficiency import (
    sample_extra_reference_pool,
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
from experiments.mvp1_3_structure_scoring.src.utils.reproducibility import (
    load_mvp1_3_configs,
    resolve_device,
    setup_logger,
)


def main() -> None:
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
    se_dir = out_dir / "sample_efficiency"
    se_dir.mkdir(parents=True, exist_ok=True)
    oracle_dir = out_dir / "oracle"
    ckpt_dir = out_dir / "metric_training" / "checkpoints"
    mvp1_1_weights_dir = REPO_ROOT / exp_cfg["mvp1_1_outputs"] / "weights" / "learned_parameters"

    logger = setup_logger("mvp1_3_sample_eff", out_dir / "logs" / "sample_efficiency.log")
    device = resolve_device(prefer_gpu=True)

    hm = build_calibrated_history_model(mvp1_1_cfg["data"])
    post_model = AnalyticPosteriorModel(hm)

    ref_sizes = [int(n) for n in eval_cfg["sample_efficiency_ref_sizes"]]
    max_ref = max(ref_sizes)
    use_stft = bool(metric_cfg["architecture"].get("use_stft_features", True))
    tau_candidates = [float(t) for t in eval_cfg["tau_candidates"]]
    methods = list(metric_cfg["methods"]) + ["posterior_oracle"]

    # Use converged M=128, L=512 for fast multi-N_ref sweep across all 10 seeds
    M_se, L_se = 128, 512
    u_grid = make_quantile_grid(L_se)

    rows: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    for sc in exp_cfg["scenarios"]:
        gen = create_mvp1_3_generator(sc, mvp1_1_cfg["data"], hm)
        engine = load_cached_engine(gen, score_cfg, oracle_dir, device)

        for seed in exp_cfg["seeds"]:
            t0 = time.perf_counter()
            splits = generate_mvp1_1_splits(gen, mvp1_1_cfg["data"], seed=seed)
            ref_ext = sample_extra_reference_pool(gen, splits["reference"], max_ref, seed=seed)
            val_sp = splits["validation"]
            test_sp = splits["test"]

            # Fit feature standardizer on the original 600 reference split (consistent with trained weights)
            extractor = MVP11FeatureExtractor(mvp1_1_cfg["features"])
            _ = extractor.fit_transform(splits["reference"].histories)
            ref_ext_feat = extractor.transform(ref_ext.histories)
            val_feat = extractor.transform(val_sp.histories)
            test_feat = extractor.transform(test_sp.histories)

            oracle = AnalyticSlicedWassersteinOracle(
                generator=gen,
                max_projections=M_se,
                projection_seed=int(orc_cfg["random_seed"]),
                bisection_iterations=int(orc_cfg["bisection_iterations"]),
                cdf_tolerance=float(orc_cfg["cdf_tolerance"]),
            )
            _ = oracle.quantile_embedding(ref_ext.histories, M=M_se, L=L_se, cache_key="ref_ext")
            _ = oracle.quantile_embedding(val_sp.histories, M=M_se, L=L_se, cache_key="val")
            rec_test = oracle.quantile_embedding(test_sp.histories, M=M_se, L=L_se, cache_key="test")
            val_oracle_full = oracle.distance_matrix(val_sp.histories, ref_ext.histories, M=M_se, L=L_se, key1="val", key2="ref_ext")
            test_oracle_full = oracle.distance_matrix(test_sp.histories, ref_ext.histories, M=M_se, L=L_se, key1="test", key2="ref_ext")
            q_test = post_model.posterior_prob(test_sp.histories)
            projections_m = oracle.get_projections(M_se)

            # Precompute full (N_val, max_ref) and (N_test, max_ref) distance matrices per method once
            for m in methods:
                val_dist_full = compute_mvp1_3_distance_matrix(
                    m, val_feat, ref_ext_feat, val_oracle_full, mvp1_1_weights_dir, ckpt_dir, sc, seed, use_stft, device
                )
                test_dist_full = compute_mvp1_3_distance_matrix(
                    m, test_feat, ref_ext_feat, test_oracle_full, mvp1_1_weights_dir, ckpt_dir, sc, seed, use_stft, device
                )

                for n_ref in ref_sizes:
                    vd = val_dist_full[:, :n_ref]
                    td = test_dist_full[:, :n_ref]
                    tod = test_oracle_full[:, :n_ref]
                    rf_sub = ref_ext.futures[:n_ref]
                    r_ids = ref_ext.episode_ids[:n_ref]

                    best_tau, _ = select_best_tau_on_validation(
                        val_dist_matrix=vd,
                        val_futures=val_sp.futures,
                        ref_futures=rf_sub,
                        tau_candidates=tau_candidates,
                        device=device,
                        val_episode_ids=val_sp.episode_ids,
                        ref_episode_ids=r_ids,
                    )
                    w, neff = compute_full_softmax_weights(td, tau=best_tau, query_episode_ids=test_sp.episode_ids, ref_episode_ids=r_ids)
                    sp = float(np.mean(compute_distance_spearman(td, tod)))
                    r30 = float(np.mean(compute_topk_recall(td, tod, k=min(30, n_ref))))
                    de = evaluate_local_distribution_suite(
                        weights=w,
                        ref_futures=rf_sub,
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
                    rows.append(
                        {
                            "scenario": sc,
                            "seed": seed,
                            "method": m,
                            "n_ref": n_ref,
                            "selected_tau": best_tau,
                            "n_eff_mean": float(np.mean(neff)),
                            "distance_spearman": sp,
                            "recall_at_30": r30,
                            "local_sw2": float(np.mean(de["local_sw2"])),
                            "local_variogram_score": float(np.mean(de["local_variogram_score"])),
                            "local_tail_crps": float(np.mean(de["local_tail_crps"])),
                        }
                    )
            logger.info("[SAMPLE EFF] %s | seed=%d done in %.1fs", sc, seed, time.perf_counter() - t0)

    df = pd.DataFrame(rows)
    df.to_csv(se_dir / "sample_efficiency_per_seed.csv", index=False)
    sum_df = (
        df.groupby(["scenario", "method", "n_ref"], as_index=False)
        .agg(
            local_sw2_mean=("local_sw2", "mean"),
            local_sw2_std=("local_sw2", "std"),
            local_vs_mean=("local_variogram_score", "mean"),
            local_vs_std=("local_variogram_score", "std"),
            local_tw_mean=("local_tail_crps", "mean"),
            local_tw_std=("local_tail_crps", "std"),
            spearman_mean=("distance_spearman", "mean"),
            recall30_mean=("recall_at_30", "mean"),
            neff_mean=("n_eff_mean", "mean"),
        )
    )
    sum_df.to_csv(se_dir / "sample_efficiency_summary.csv", index=False)
    logger.info("Phase 5 Sample Efficiency complete in %.1fs", time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
