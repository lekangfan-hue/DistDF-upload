"""Experiment orchestrator with strict split isolation, checkpoint resume, and structured logging."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

from src.data_generators import create_generator, generate_dataset_splits
from src.distance_metrics import compute_distance_matrix
from src.evaluation_metrics import (
    compute_energy_score_batch,
    compute_neighborhood_quality,
    compute_oracle_sliced_wasserstein2,
)
from src.feature_extractor import TimeFrequencyFeatureExtractor
from src.metric_learning import train_future_score_metric
from src.neighborhood import build_knn_neighborhood, select_best_tau_on_validation
from src.oracle_distribution import build_shared_oracle_bundle


def load_config(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("DistDF")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def evaluate_method_on_test(
    method: str,
    test_dist_matrix: np.ndarray,
    k: int,
    tau: float,
    ref_futures: np.ndarray,
    test_futures: np.ndarray,
    oracle_samples: np.ndarray,
    projections: np.ndarray,
    quantile_points: int,
    test_latent_params: List[Dict[str, Any]],
    ref_latent_params: List[Dict[str, Any]],
    generator: Any,
    test_episode_ids: Sequence[str],
    ref_episode_ids: Sequence[str],
) -> Dict[str, Any]:
    """Evaluate one method at a fixed (K, tau) on Test with shared Oracle bundle."""
    nb = build_knn_neighborhood(
        test_dist_matrix,
        k=k,
        tau=tau,
        query_episode_ids=test_episode_ids,
        ref_episode_ids=ref_episode_ids,
    )
    nb_futures = ref_futures[nb.indices]  # (N_test, K, H, D)

    sw2, sw2_sq = compute_oracle_sliced_wasserstein2(
        neighbor_futures=nb_futures,
        weights=nb.weights,
        oracle_samples=oracle_samples,
        projections=projections,
        quantile_points=quantile_points,
    )
    test_es = compute_energy_score_batch(nb_futures, nb.weights, test_futures)
    quality = compute_neighborhood_quality(
        neighbor_indices=nb.indices,
        weights=nb.weights,
        neighbor_futures=nb_futures,
        oracle_samples=oracle_samples,
        query_latent_params=test_latent_params,
        ref_latent_params=ref_latent_params,
        generator=generator,
    )

    return {
        "neighborhood": nb,
        "sw2": sw2,
        "sw2_sq": sw2_sq,
        "test_es": test_es,
        **quality,
    }


def run_single_experiment(
    dataset_name: str,
    seed: int,
    cfg: Dict[str, Any],
    project_root: Path,
    logger: logging.Logger,
    force: bool = False,
    save_case_study: bool = False,
) -> Dict[str, Any]:
    """Run all 4 methods + K/tau sensitivity for a single (dataset, seed) pair."""
    out_dir = project_root / cfg["project"]["output_dir"]
    raw_dir = out_dir / "raw"
    ckpt_dir = out_dir / "checkpoints"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    done_marker = raw_dir / f"{dataset_name}_seed{seed}_DONE.json"
    if done_marker.exists() and cfg["runtime"].get("resume", True) and not force:
        logger.info("[SKIP] %s | seed=%d already completed (%s)", dataset_name, seed, done_marker.name)
        with open(done_marker, "r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.perf_counter()
    logger.info("[START] %s | seed=%d", dataset_name, seed)

    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    nb_cfg = cfg["neighborhood"]
    train_cfg = cfg["metric_learning"]
    eval_cfg = cfg["evaluation"]

    default_k = int(nb_cfg["default_K"])
    k_candidates = [int(x) for x in nb_cfg["K_candidates"]]
    tau_candidates = [float(x) for x in nb_cfg["tau_candidates"]]
    methods = list(eval_cfg["methods"])

    # 1. Generate strictly independent splits
    generator = create_generator(dataset_name, data_cfg)
    splits = generate_dataset_splits(generator, data_cfg, seed=seed)
    ref_sp = splits["reference"]
    tr_sp = splits["metric_train"]
    val_sp = splits["validation"]
    test_sp = splits["test"]

    # 2. Fit feature extractor on Reference ONLY, transform all splits
    extractor = TimeFrequencyFeatureExtractor(feat_cfg)
    ref_feat = extractor.fit_transform(ref_sp.histories)
    tr_feat = extractor.transform(tr_sp.histories)
    val_feat = extractor.transform(val_sp.histories)
    test_feat = extractor.transform(test_sp.histories)

    # 3. Train Future-score Learned Metric (strictly Reference + Metric Train + Validation)
    train_res = train_future_score_metric(
        ref_bundle=ref_feat,
        ref_futures=ref_sp.futures,
        train_bundle=tr_feat,
        train_futures=tr_sp.futures,
        val_bundle=val_feat,
        val_futures=val_sp.futures,
        k=default_k,
        train_cfg=train_cfg,
        seed=seed,
        preferred_device=cfg["runtime"].get("device", "cuda:0"),
        ref_episode_ids=ref_sp.episode_ids,
        train_episode_ids=tr_sp.episode_ids,
        val_episode_ids=val_sp.episode_ids,
    )
    learned_params = train_res.best_params

    # Save learned metric weights and training log
    np.savez(
        ckpt_dir / f"{dataset_name}_seed{seed}_learned_metric.npz",
        lambda_t=np.array(learned_params["lambda_t"], dtype=np.float64),
        lambda_f=np.array(learned_params["lambda_f"], dtype=np.float64),
        p_t=learned_params["p_t"],
        p_f=learned_params["p_f"],
        history_shape=np.array(ref_feat.history_shape, dtype=np.int64),
        stft_shape=np.array(ref_feat.stft_shape, dtype=np.int64),
        stft_freqs=ref_feat.stft_freqs,
        stft_times=ref_feat.stft_times,
    )
    pd.DataFrame(train_res.history).to_csv(
        ckpt_dir / f"{dataset_name}_seed{seed}_train_history.csv", index=False
    )

    # 4. Build shared Oracle samples and shared SW2 projections for Test
    oracle_bundle = build_shared_oracle_bundle(
        generator=generator,
        test_latent_params=test_sp.latent_params,
        num_oracle_samples=int(eval_cfg["oracle_samples"]),
        num_projections=int(eval_cfg["num_projections"]),
        seed=seed,
    )
    q_points = int(eval_cfg["quantile_points"])

    # Precompute Validation and Test distance matrices for all 4 methods
    val_dists: Dict[str, np.ndarray] = {}
    test_dists: Dict[str, np.ndarray] = {}
    for m in methods:
        lp = learned_params if m == "future_score_learned" else None
        val_dists[m] = compute_distance_matrix(m, val_feat, ref_feat, learned_params=lp)
        test_dists[m] = compute_distance_matrix(m, test_feat, ref_feat, learned_params=lp)

    # 5. Main comparison at fixed K = default_K (30) with Validation-selected tau per method
    main_rows: List[Dict[str, Any]] = []
    per_query_rows: List[Dict[str, Any]] = []
    selected_taus: Dict[str, float] = {}
    main_eval_cache: Dict[str, Dict[str, Any]] = {}

    for m in methods:
        best_tau, val_tau_scores = select_best_tau_on_validation(
            val_dist_matrix=val_dists[m],
            val_futures=val_sp.futures,
            ref_futures=ref_sp.futures,
            k=default_k,
            tau_candidates=tau_candidates,
            val_episode_ids=val_sp.episode_ids,
            ref_episode_ids=ref_sp.episode_ids,
        )
        selected_taus[m] = best_tau
        res = evaluate_method_on_test(
            method=m,
            test_dist_matrix=test_dists[m],
            k=default_k,
            tau=best_tau,
            ref_futures=ref_sp.futures,
            test_futures=test_sp.futures,
            oracle_samples=oracle_bundle.oracle_samples,
            projections=oracle_bundle.projections,
            quantile_points=q_points,
            test_latent_params=test_sp.latent_params,
            ref_latent_params=ref_sp.latent_params,
            generator=generator,
            test_episode_ids=test_sp.episode_ids,
            ref_episode_ids=ref_sp.episode_ids,
        )
        main_eval_cache[m] = res

        main_rows.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "method": m,
                "K": default_k,
                "selected_tau": best_tau,
                "val_es_at_selected_tau": val_tau_scores[best_tau],
                "oracle_sw2_mean": float(np.mean(res["sw2"])),
                "oracle_sw2_std_across_queries": float(np.std(res["sw2"])),
                "oracle_sw2_sq_mean": float(np.mean(res["sw2_sq"])),
                "test_es_mean": float(np.mean(res["test_es"])),
                "test_es_std_across_queries": float(np.std(res["test_es"])),
                "n_eff_mean": float(np.mean(res["n_eff"])),
                "n_eff_std": float(np.std(res["n_eff"])),
                "latent_dist_mean": float(np.mean(res["weighted_latent_dist"])),
                "mean_l2_error": float(np.mean(res["mean_l2_error"])),
                "std_l2_error": float(np.mean(res["std_l2_error"])),
                "lambda_t": learned_params["lambda_t"] if m == "future_score_learned" else (1.0 if m == "euclidean" else (0.0 if m == "stft" else 0.5)),
                "lambda_f": learned_params["lambda_f"] if m == "future_score_learned" else (0.0 if m == "euclidean" else (1.0 if m == "stft" else 0.5)),
            }
        )

        for qi in range(len(test_sp)):
            per_query_rows.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "query_idx": qi,
                    "episode_id": test_sp.episode_ids[qi],
                    "method": m,
                    "K": default_k,
                    "tau": best_tau,
                    "oracle_sw2": float(res["sw2"][qi]),
                    "oracle_sw2_sq": float(res["sw2_sq"][qi]),
                    "test_es": float(res["test_es"][qi]),
                    "n_eff": float(res["n_eff"][qi]),
                    "weighted_latent_dist": float(res["weighted_latent_dist"][qi]),
                    "mean_l2_error": float(res["mean_l2_error"][qi]),
                    "std_l2_error": float(res["std_l2_error"][qi]),
                    "regime_scalar": float(res["regime_scalar"][qi]),
                }
            )

    # 6. K sensitivity (K in K_candidates, Validation-selected tau per (method, K))
    k_rows: List[Dict[str, Any]] = []
    for k_val in k_candidates:
        for m in methods:
            if k_val == default_k:
                best_tau = selected_taus[m]
                res = main_eval_cache[m]
            else:
                best_tau, _ = select_best_tau_on_validation(
                    val_dist_matrix=val_dists[m],
                    val_futures=val_sp.futures,
                    ref_futures=ref_sp.futures,
                    k=k_val,
                    tau_candidates=tau_candidates,
                    val_episode_ids=val_sp.episode_ids,
                    ref_episode_ids=ref_sp.episode_ids,
                )
                res = evaluate_method_on_test(
                    method=m,
                    test_dist_matrix=test_dists[m],
                    k=k_val,
                    tau=best_tau,
                    ref_futures=ref_sp.futures,
                    test_futures=test_sp.futures,
                    oracle_samples=oracle_bundle.oracle_samples,
                    projections=oracle_bundle.projections,
                    quantile_points=q_points,
                    test_latent_params=test_sp.latent_params,
                    ref_latent_params=ref_sp.latent_params,
                    generator=generator,
                    test_episode_ids=test_sp.episode_ids,
                    ref_episode_ids=ref_sp.episode_ids,
                )
            k_rows.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "method": m,
                    "K": k_val,
                    "selected_tau": best_tau,
                    "oracle_sw2_mean": float(np.mean(res["sw2"])),
                    "oracle_sw2_sq_mean": float(np.mean(res["sw2_sq"])),
                    "test_es_mean": float(np.mean(res["test_es"])),
                    "n_eff_mean": float(np.mean(res["n_eff"])),
                    "latent_dist_mean": float(np.mean(res["weighted_latent_dist"])),
                }
            )

    # 7. Tau sensitivity (tau in tau_candidates, fixed K = default_K)
    tau_rows: List[Dict[str, Any]] = []
    for tau_val in tau_candidates:
        for m in methods:
            if abs(tau_val - selected_taus[m]) < 1e-12:
                res = main_eval_cache[m]
            else:
                res = evaluate_method_on_test(
                    method=m,
                    test_dist_matrix=test_dists[m],
                    k=default_k,
                    tau=tau_val,
                    ref_futures=ref_sp.futures,
                    test_futures=test_sp.futures,
                    oracle_samples=oracle_bundle.oracle_samples,
                    projections=oracle_bundle.projections,
                    quantile_points=q_points,
                    test_latent_params=test_sp.latent_params,
                    ref_latent_params=ref_sp.latent_params,
                    generator=generator,
                    test_episode_ids=test_sp.episode_ids,
                    ref_episode_ids=ref_sp.episode_ids,
                )
            tau_rows.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "method": m,
                    "K": default_k,
                    "tau": tau_val,
                    "oracle_sw2_mean": float(np.mean(res["sw2"])),
                    "oracle_sw2_sq_mean": float(np.mean(res["sw2_sq"])),
                    "test_es_mean": float(np.mean(res["test_es"])),
                    "n_eff_mean": float(np.mean(res["n_eff"])),
                    "latent_dist_mean": float(np.mean(res["weighted_latent_dist"])),
                }
            )

    # 8. Optional case study snapshot for Figure 8 (neighbor trajectories & failure cases)
    if save_case_study:
        sw2_euc = main_eval_cache["euclidean"]["sw2"]
        sw2_cat = main_eval_cache["concat_euclidean"]["sw2"]
        sw2_lrn = main_eval_cache["future_score_learned"]["sw2"]
        gain_vs_cat = sw2_cat - sw2_lrn  # positive = learned metric wins

        # Pick 3 illustrative test queries: strong gain, median gain, and failure case (worst gain)
        order = np.argsort(gain_vs_cat)
        chosen = [int(order[-1]), int(order[len(order) // 2]), int(order[0])]
        case_payload: Dict[str, Any] = {
            "chosen_query_indices": np.array(chosen, dtype=np.int64),
            "query_histories": test_sp.histories[chosen],
            "query_futures": test_sp.futures[chosen],
            "oracle_samples": oracle_bundle.oracle_samples[chosen],
            "regime_scalars": np.array([generator.get_regime_scalar(test_sp.latent_params[i]) for i in chosen]),
        }
        for m in methods:
            nb = main_eval_cache[m]["neighborhood"]
            case_payload[f"{m}_neighbor_futures"] = ref_sp.futures[nb.indices[chosen]]
            case_payload[f"{m}_neighbor_weights"] = nb.weights[chosen]
            case_payload[f"{m}_sw2"] = main_eval_cache[m]["sw2"][chosen]
            case_payload[f"{m}_es"] = main_eval_cache[m]["test_es"][chosen]
            case_payload[f"{m}_neff"] = main_eval_cache[m]["n_eff"][chosen]
        np.savez(ckpt_dir / f"{dataset_name}_seed{seed}_case_study.npz", **case_payload)

    # 9. Save per-run raw CSVs and DONE marker
    pd.DataFrame(main_rows).to_csv(raw_dir / f"{dataset_name}_seed{seed}_main.csv", index=False)
    pd.DataFrame(per_query_rows).to_csv(raw_dir / f"{dataset_name}_seed{seed}_per_query.csv", index=False)
    pd.DataFrame(k_rows).to_csv(raw_dir / f"{dataset_name}_seed{seed}_k_sensitivity.csv", index=False)
    pd.DataFrame(tau_rows).to_csv(raw_dir / f"{dataset_name}_seed{seed}_tau_sensitivity.csv", index=False)

    elapsed = time.perf_counter() - t0
    meta = {
        "dataset": dataset_name,
        "seed": seed,
        "device_used": train_res.device_used,
        "best_epoch": train_res.best_epoch,
        "best_val_es": train_res.best_val_es,
        "lambda_t": learned_params["lambda_t"],
        "lambda_f": learned_params["lambda_f"],
        "selected_taus": selected_taus,
        "elapsed_seconds": round(elapsed, 2),
    }
    with open(done_marker, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info(
        "[DONE]  %s | seed=%d | %.2fs | best_ep=%d | lam_t=%.3f lam_f=%.3f | SW2(E=%.4f, F=%.4f, C=%.4f, L=%.4f)",
        dataset_name,
        seed,
        elapsed,
        train_res.best_epoch,
        learned_params["lambda_t"],
        learned_params["lambda_f"],
        main_rows[0]["oracle_sw2_mean"],
        main_rows[1]["oracle_sw2_mean"],
        main_rows[2]["oracle_sw2_mean"],
        main_rows[3]["oracle_sw2_mean"],
    )
    return meta


def aggregate_raw_outputs(cfg: Dict[str, Any], project_root: Path) -> None:
    """Concatenate per-(dataset, seed) raw CSVs into consolidated raw files."""
    raw_dir = project_root / cfg["project"]["output_dir"] / "raw"
    for suffix, out_name in [
        ("_main.csv", "main_results_all_seeds.csv"),
        ("_per_query.csv", "per_query_all_seeds.csv"),
        ("_k_sensitivity.csv", "k_sensitivity_all_seeds.csv"),
        ("_tau_sensitivity.csv", "tau_sensitivity_all_seeds.csv"),
    ]:
        files = sorted(raw_dir.glob(f"*{suffix}"))
        if not files:
            continue
        df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        df.to_csv(raw_dir / out_name, index=False)


def run_full_experiment(
    cfg: Dict[str, Any],
    project_root: Path,
    datasets: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    force: bool = False,
) -> List[Dict[str, Any]]:
    """Run all configured (dataset, seed) experiments with resume support."""
    log_path = project_root / cfg["project"]["output_dir"] / "logs" / "experiment.log"
    logger = setup_logger(log_path)

    all_datasets = [
        name for name, dcfg in cfg["data"]["datasets"].items() if dcfg.get("enabled", True)
    ]
    target_datasets = list(datasets) if datasets else all_datasets
    target_seeds = [int(s) for s in (seeds if seeds else cfg["data"]["random_seeds"])]
    first_seed = int(cfg["data"]["random_seeds"][0])

    logger.info(
        "Starting DCLF-MVP1 run | datasets=%s | seeds=%s | device=%s",
        target_datasets,
        target_seeds,
        cfg["runtime"].get("device", "cuda:0"),
    )

    metas: List[Dict[str, Any]] = []
    for ds in target_datasets:
        for seed in target_seeds:
            meta = run_single_experiment(
                dataset_name=ds,
                seed=seed,
                cfg=cfg,
                project_root=project_root,
                logger=logger,
                force=force,
                save_case_study=(seed == first_seed),
            )
            metas.append(meta)

    aggregate_raw_outputs(cfg, project_root)
    logger.info("Aggregated raw CSV tables successfully.")
    return metas
