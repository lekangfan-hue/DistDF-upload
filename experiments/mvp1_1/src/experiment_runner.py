"""Fault-tolerant experiment orchestrator for DCLF-MVP1.1 with resume, manifest, and ablations."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

from src.oracle_distribution import sample_unit_projections
from experiments.mvp1_1.src.data_generators import (
    SharedHistoryModel,
    build_calibrated_history_model,
    create_scenario_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_1.src.distribution_metrics import (
    compute_mean_and_covariance_errors,
    compute_oracle_distance_alignment,
    compute_posterior_sw2_batch,
    compute_tail_quantile_and_coverage_errors,
    compute_test_energy_score,
    compute_variogram_score,
)
from experiments.mvp1_1.src.feature_extractor import (
    MVP11FeatureExtractor,
    summarize_learned_weights,
)
from experiments.mvp1_1.src.metric_methods import (
    compute_full_softmax_weights,
    compute_hard_topk_weights,
    compute_method_distance_matrix,
    resolve_accelerator,
    select_best_tau_on_validation,
    train_diagonal_metric,
)
from experiments.mvp1_1.src.posterior_oracle import PosteriorOracle


def load_mvp1_1_config(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_mvp1_1_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("DCLF_MVP1_1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _get_git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def collect_environment_info(repo_root: Path, device: torch.device) -> Dict[str, Any]:
    gpu_name = "cpu"
    if device.type == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(device.index or 0)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _get_git_commit(repo_root),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_runtime_version": str(torch.version.cuda),
        "cudnn_version": str(torch.backends.cudnn.version()),
        "device_used": str(device),
        "gpu_model": gpu_name,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }


def run_single_seed_scenario(
    scenario_name: str,
    seed: int,
    cfg: Dict[str, Any],
    history_model: SharedHistoryModel,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    force: bool = False,
    sizes_override: Optional[Dict[str, int]] = None,
    run_ablations: bool = True,
) -> Dict[str, Any]:
    """Execute one (scenario, seed) across all 6 methods + tau/top-K ablations."""
    raw_seed_dir = out_dir / "raw" / "seeds"
    weights_dir = out_dir / "weights" / "learned_parameters"
    raw_seed_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    done_marker = raw_seed_dir / f"{scenario_name}_seed{seed}_DONE.json"
    if done_marker.exists() and cfg["device"].get("resume", True) and not force:
        logger.info("[SKIP] %s | seed=%d (already completed)", scenario_name, seed)
        with open(done_marker, "r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.perf_counter()
    logger.info("[START] %s | seed=%d", scenario_name, seed)

    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]
    abl_cfg = cfg.get("ablations", {})

    methods = list(eval_cfg["methods"])
    tau_candidates = [float(t) for t in train_cfg["tau_candidates"]]
    proj_seed = int(eval_cfg["projection_seed"]) + int(seed)
    oracle_m = int(eval_cfg["oracle_projection_count"])
    oracle_s = int(eval_cfg["oracle_distance_samples"])
    eval_m = int(eval_cfg.get("posterior_eval_projections", 64))
    eval_s = int(eval_cfg["posterior_eval_samples"])
    q_grid = int(eval_cfg.get("quantile_grid_points", 256))
    var_p = float(eval_cfg.get("variogram_p", 0.5))
    var_lags = [int(x) for x in eval_cfg.get("variogram_lags", [1, 2, 4, 8, 16])]
    tail_probs = [float(x) for x in eval_cfg.get("tail_quantiles", [0.01, 0.05, 0.95, 0.99])]
    recall_k = int(eval_cfg.get("recall_k", 30))
    sig_ch = int(data_cfg.get("signal_channels", 2))

    # 1. Generate strictly independent splits
    generator = create_scenario_generator(scenario_name, data_cfg, history_model=history_model)
    splits = generate_mvp1_1_splits(generator, data_cfg, seed=seed, sizes_override=sizes_override)
    tr_sp = splits["metric_train"]
    ref_sp = splits["reference"]
    val_sp = splits["validation"]
    test_sp = splits["test"]

    # 2. Fit feature extractor on Reference (training-side) ONLY; never Validation or Test
    extractor = MVP11FeatureExtractor(feat_cfg)
    ref_feat = extractor.fit_transform(ref_sp.histories)
    tr_feat = extractor.transform(tr_sp.histories)
    val_feat = extractor.transform(val_sp.histories)
    test_feat = extractor.transform(test_sp.histories)

    # 3. Train MSE-Metric and ES-Metric (strict parity: identical inputs, model, optimizer, budget, NO z/Oracle/Test)
    mse_out = train_diagonal_metric(
        objective="mse",
        ref_bundle=ref_feat,
        ref_futures=ref_sp.futures,
        train_bundle=tr_feat,
        train_futures=tr_sp.futures,
        val_bundle=val_feat,
        val_futures=val_sp.futures,
        train_cfg=train_cfg,
        seed=seed,
        accelerator=str(device),
        ref_episode_ids=ref_sp.episode_ids,
        train_episode_ids=tr_sp.episode_ids,
        val_episode_ids=val_sp.episode_ids,
    )
    es_out = train_diagonal_metric(
        objective="es",
        ref_bundle=ref_feat,
        ref_futures=ref_sp.futures,
        train_bundle=tr_feat,
        train_futures=tr_sp.futures,
        val_bundle=val_feat,
        val_futures=val_sp.futures,
        train_cfg=train_cfg,
        seed=seed,
        accelerator=str(device),
        ref_episode_ids=ref_sp.episode_ids,
        train_episode_ids=tr_sp.episode_ids,
        val_episode_ids=val_sp.episode_ids,
    )
    assert mse_out.num_parameters == es_out.num_parameters, "MSE-Metric and ES-Metric parameter count mismatch!"

    # Save learned weights and training curves
    weight_rows: List[Dict[str, Any]] = []
    for m_name, out_obj in [("mse_metric", mse_out), ("es_metric", es_out)]:
        np.savez(
            weights_dir / f"{scenario_name}_seed{seed}_{m_name}.npz",
            lambda_t=np.array(out_obj.params["lambda_t"], dtype=np.float64),
            lambda_f=np.array(out_obj.params["lambda_f"], dtype=np.float64),
            p_t=out_obj.params["p_t"],
            p_f=out_obj.params["p_f"],
            history_shape=np.array(ref_feat.history_shape, dtype=np.int64),
            stft_shape=np.array(ref_feat.stft_shape, dtype=np.int64),
            stft_freqs=ref_feat.stft_freqs,
            stft_times=ref_feat.stft_times,
        )
        pd.DataFrame(out_obj.history).to_csv(
            weights_dir / f"{scenario_name}_seed{seed}_{m_name}_history.csv", index=False
        )
        w_sum = summarize_learned_weights(
            out_obj.params,
            history_shape=ref_feat.history_shape,
            stft_shape=ref_feat.stft_shape,
            signal_channels=sig_ch,
        )
        weight_rows.append(
            {
                "scenario": scenario_name,
                "seed": seed,
                "method": m_name,
                "num_parameters": out_obj.num_parameters,
                "best_epoch": out_obj.best_epoch,
                "best_val_loss": out_obj.best_val_loss,
                **w_sum,
            }
        )

    # 4. Build Posterior Oracle (STRICTLY for evaluation + Method 6 benchmark; never fed to MSE/ES)
    oracle = PosteriorOracle(generator)
    # Pairwise MC-SW2 distance matrices for Method 6 & distance alignment
    val_oracle_dist = oracle.posterior_sliced_wasserstein(
        val_sp.histories,
        ref_sp.histories,
        num_projections=oracle_m,
        num_samples=oracle_s,
        projection_seed=proj_seed,
        sample_seed_1=seed * 100 + 11,
        sample_seed_2=seed * 100 + 12,
        device=device,
    )
    test_oracle_dist = oracle.posterior_sliced_wasserstein(
        test_sp.histories,
        ref_sp.histories,
        num_projections=oracle_m,
        num_samples=oracle_s,
        projection_seed=proj_seed,
        sample_seed_1=seed * 100 + 21,
        sample_seed_2=seed * 100 + 12,
        device=device,
    )

    # Exact posterior predictive evaluation quantities for Test (SHARED identically across all 6 methods)
    eval_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 8888]))
    test_post_probs = oracle.posterior_prob(test_sp.histories)
    test_norm_entropy = history_model.normalized_posterior_entropy(test_sp.histories)
    test_true_means = oracle.posterior_mean(test_sp.histories)
    test_true_covs = oracle.posterior_covariance(test_sp.histories)
    test_true_quantiles = oracle.posterior_quantiles(test_sp.histories, probs=tail_probs)
    test_post_samples = oracle.posterior_predictive_samples(test_sp.histories, n_samples=eval_s, rng=eval_rng)
    eval_proj_rng = np.random.default_rng(int(eval_cfg["projection_seed"]) + int(seed) + 555)
    eval_projections = sample_unit_projections(eval_m, generator.D_Y, eval_proj_rng)

    # 5. Compute Validation & Test distance matrices for all 6 methods
    learned_map = {"mse_metric": mse_out.params, "es_metric": es_out.params}
    val_dists: Dict[str, np.ndarray] = {}
    test_dists: Dict[str, np.ndarray] = {}
    for m in methods:
        val_dists[m] = compute_method_distance_matrix(
            m, val_feat, ref_feat, learned_params=learned_map.get(m), oracle_dist_matrix=val_oracle_dist
        )
        test_dists[m] = compute_method_distance_matrix(
            m, test_feat, ref_feat, learned_params=learned_map.get(m), oracle_dist_matrix=test_oracle_dist
        )

    # 6. Main full-reference Softmax evaluation (Validation-selected tau per method)
    seed_rows: List[Dict[str, Any]] = []
    query_rows: List[Dict[str, Any]] = []
    align_rows: List[Dict[str, Any]] = []
    tau_rows: List[Dict[str, Any]] = []
    topk_rows: List[Dict[str, Any]] = []
    selected_taus: Dict[str, float] = {}

    for m in methods:
        best_tau, val_tau_scores = select_best_tau_on_validation(
            val_dist_matrix=val_dists[m],
            val_futures=val_sp.futures,
            ref_futures=ref_sp.futures,
            tau_candidates=tau_candidates,
            device=device,
            val_episode_ids=val_sp.episode_ids,
            ref_episode_ids=ref_sp.episode_ids,
        )
        selected_taus[m] = best_tau

        weights, n_eff = compute_full_softmax_weights(
            test_dists[m],
            tau=best_tau,
            query_episode_ids=test_sp.episode_ids,
            ref_episode_ids=ref_sp.episode_ids,
        )

        sw2, sw2_sq = compute_posterior_sw2_batch(
            weights, ref_sp.futures, test_post_samples, eval_projections, quantile_grid_points=q_grid, device=device
        )
        es_vals = compute_test_energy_score(weights, ref_sp.futures, test_sp.futures, device=device)
        mc_errs = compute_mean_and_covariance_errors(
            weights, ref_sp.futures, test_true_means, test_true_covs, device=device
        )
        vs_vals = compute_variogram_score(weights, ref_sp.futures, test_sp.futures, p=var_p, lags=var_lags)
        tail_res = compute_tail_quantile_and_coverage_errors(
            weights, ref_sp.futures, test_sp.futures, test_true_quantiles, probs=tail_probs, device=device
        )
        align = compute_oracle_distance_alignment(test_dists[m], test_oracle_dist, recall_k=recall_k)

        mean_rmse = float(np.sqrt(np.mean(mc_errs["mean_sq_err"])))

        seed_rows.append(
            {
                "scenario": scenario_name,
                "seed": seed,
                "method": m,
                "selected_tau": best_tau,
                "val_es_at_selected_tau": val_tau_scores[best_tau],
                "posterior_sw2": float(np.mean(sw2)),
                "posterior_sw2_sq": float(np.mean(sw2_sq)),
                "energy_score": float(np.mean(es_vals)),
                "mean_rmse": mean_rmse,
                "mean_l2_err": float(np.mean(mc_errs["mean_l2_err"])),
                "cov_error": float(np.mean(mc_errs["cov_rel_err"])),
                "corr_error": float(np.mean(mc_errs["corr_rel_err"])),
                "variogram_score": float(np.mean(vs_vals)),
                "tail_error": float(np.mean(tail_res["tail_error"])),
                "q01_err": float(np.mean(tail_res["q01_err"])),
                "q05_err": float(np.mean(tail_res["q05_err"])),
                "q95_err": float(np.mean(tail_res["q95_err"])),
                "q99_err": float(np.mean(tail_res["q99_err"])),
                "tail_coverage_error": float(tail_res["dataset_tail_coverage_error"]),
                "oracle_spearman": float(np.mean(align["spearman"])),
                "topk_recall": float(np.mean(align["topk_recall"])),
                "topk_jaccard": float(np.mean(align["topk_jaccard"])),
                "n_eff_mean": float(np.mean(n_eff)),
                "n_eff_std": float(np.std(n_eff)),
                "pilot_norm_entropy": history_model.pilot_norm_entropy,
                "test_norm_entropy_mean": float(np.mean(test_norm_entropy)),
            }
        )

        align_rows.append(
            {
                "scenario": scenario_name,
                "seed": seed,
                "method": m,
                "spearman_mean": float(np.mean(align["spearman"])),
                "spearman_std": float(np.std(align["spearman"])),
                "topk_recall_mean": float(np.mean(align["topk_recall"])),
                "topk_recall_std": float(np.std(align["topk_recall"])),
                "topk_jaccard_mean": float(np.mean(align["topk_jaccard"])),
                "topk_jaccard_std": float(np.std(align["topk_jaccard"])),
            }
        )

        for qi in range(len(test_sp)):
            query_rows.append(
                {
                    "scenario": scenario_name,
                    "seed": seed,
                    "query_idx": qi,
                    "true_state": int(test_sp.states[qi]),
                    "posterior_norm_entropy": float(test_norm_entropy[qi]),
                    "posterior_max_prob": float(np.max(test_post_probs[qi])),
                    "method": m,
                    "selected_tau": best_tau,
                    "posterior_sw2": float(sw2[qi]),
                    "energy_score": float(es_vals[qi]),
                    "mean_l2_err": float(mc_errs["mean_l2_err"][qi]),
                    "cov_error": float(mc_errs["cov_rel_err"][qi]),
                    "variogram_score": float(vs_vals[qi]),
                    "tail_error": float(tail_res["tail_error"][qi]),
                    "oracle_spearman": float(align["spearman"][qi]),
                    "topk_recall": float(align["topk_recall"][qi]),
                    "n_eff": float(n_eff[qi]),
                }
            )

        # 7. Temperature sensitivity ablation (tau -> N_eff -> Posterior-SW2)
        if run_ablations:
            for tau_val in tau_candidates:
                if abs(tau_val - best_tau) < 1e-12:
                    sw2_t, es_t, neff_t = sw2, es_vals, n_eff
                else:
                    w_t, neff_t = compute_full_softmax_weights(test_dists[m], tau=tau_val)
                    sw2_t, _ = compute_posterior_sw2_batch(
                        w_t, ref_sp.futures, test_post_samples, eval_projections, quantile_grid_points=q_grid, device=device
                    )
                    es_t = compute_test_energy_score(w_t, ref_sp.futures, test_sp.futures, device=device)
                tau_rows.append(
                    {
                        "scenario": scenario_name,
                        "seed": seed,
                        "method": m,
                        "tau": tau_val,
                        "posterior_sw2": float(np.mean(sw2_t)),
                        "energy_score": float(np.mean(es_t)),
                        "n_eff_mean": float(np.mean(neff_t)),
                        "n_eff_std": float(np.std(neff_t)),
                    }
                )

            # 8. Supplementary Hard Top-K ablation (kept strictly separate from main statistics!)
            for k_val in [int(x) for x in abl_cfg.get("hard_topk_values", [10, 30, 50])]:
                k_tau, _ = select_best_tau_on_validation(
                    val_dist_matrix=val_dists[m],
                    val_futures=val_sp.futures,
                    ref_futures=ref_sp.futures,
                    tau_candidates=tau_candidates,
                    device=device,
                    hard_topk=k_val,
                )
                w_k, neff_k = compute_hard_topk_weights(test_dists[m], k=k_val, tau=k_tau)
                sw2_k, _ = compute_posterior_sw2_batch(
                    w_k, ref_sp.futures, test_post_samples, eval_projections, quantile_grid_points=q_grid, device=device
                )
                es_k = compute_test_energy_score(w_k, ref_sp.futures, test_sp.futures, device=device)
                topk_rows.append(
                    {
                        "scenario": scenario_name,
                        "seed": seed,
                        "method": m,
                        "K": k_val,
                        "selected_tau": k_tau,
                        "posterior_sw2": float(np.mean(sw2_k)),
                        "energy_score": float(np.mean(es_k)),
                        "n_eff_mean": float(np.mean(neff_k)),
                    }
                )

    # Save per-seed raw CSVs
    pd.DataFrame(seed_rows).to_csv(raw_seed_dir / f"{scenario_name}_seed{seed}_per_seed.csv", index=False)
    pd.DataFrame(query_rows).to_csv(raw_seed_dir / f"{scenario_name}_seed{seed}_per_query.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(raw_seed_dir / f"{scenario_name}_seed{seed}_weights.csv", index=False)
    pd.DataFrame(align_rows).to_csv(raw_seed_dir / f"{scenario_name}_seed{seed}_alignment.csv", index=False)
    if run_ablations:
        pd.DataFrame(tau_rows).to_csv(raw_seed_dir / f"{scenario_name}_seed{seed}_tau.csv", index=False)
        pd.DataFrame(topk_rows).to_csv(raw_seed_dir / f"{scenario_name}_seed{seed}_hard_topk.csv", index=False)

    elapsed = time.perf_counter() - t0
    sw2_map = {r["method"]: r["posterior_sw2"] for r in seed_rows}
    meta = {
        "scenario": scenario_name,
        "seed": seed,
        "status": "completed",
        "elapsed_seconds": round(elapsed, 2),
        "mse_best_epoch": mse_out.best_epoch,
        "es_best_epoch": es_out.best_epoch,
        "selected_taus": selected_taus,
        "posterior_sw2": sw2_map,
    }
    with open(done_marker, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info(
        "[DONE]  %s | seed=%d | %.1fs | ep(MSE=%d,ES=%d) | SW2(E=%.3f, F=%.3f, C=%.3f, MSE=%.3f, ES=%.3f, O=%.3f)",
        scenario_name,
        seed,
        elapsed,
        mse_out.best_epoch,
        es_out.best_epoch,
        sw2_map["euclidean"],
        sw2_map["stft"],
        sw2_map["concat_euclidean"],
        sw2_map["mse_metric"],
        sw2_map["es_metric"],
        sw2_map["posterior_oracle"],
    )
    return meta


def run_mc_oracle_convergence_ablation(
    cfg: Dict[str, Any],
    history_model: SharedHistoryModel,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Ablation E: Verify Posterior-SW2 convergence across projections, sample sizes, and MC seeds."""
    logger.info("[ABLATION E] Running Oracle Monte Carlo convergence check...")
    abl_cfg = cfg["ablations"]
    data_cfg = cfg["data"]
    n_q = int(abl_cfg.get("mc_convergence_queries", 100))
    proj_list = [int(x) for x in abl_cfg.get("mc_convergence_projections", [16, 32, 64])]
    samp_list = [int(x) for x in abl_cfg.get("mc_convergence_samples", [128, 256, 512, 1024])]
    mc_seeds = [int(x) for x in abl_cfg.get("mc_convergence_seeds", [20261201, 20261202, 20261203])]
    first_seed = int(cfg["training"]["seeds"][0])

    rows: List[Dict[str, Any]] = []
    for sc in [k for k, v in data_cfg["scenarios"].items() if v.get("enabled", True)]:
        gen = create_scenario_generator(sc, data_cfg, history_model=history_model)
        splits = generate_mvp1_1_splits(gen, data_cfg, seed=first_seed)
        X_sub = splits["test"].histories[:n_q]
        X_ref = splits["reference"].histories[:150]
        oracle = PosteriorOracle(gen)

        for m_proj in proj_list:
            for n_samp in samp_list:
                for mc_s in mc_seeds:
                    # Distance between X_sub and X_ref
                    d_mat = oracle.posterior_sliced_wasserstein(
                        X_sub,
                        X_ref,
                        num_projections=m_proj,
                        num_samples=n_samp,
                        projection_seed=mc_s,
                        sample_seed_1=mc_s + 11,
                        sample_seed_2=mc_s + 22,
                        device=device,
                    )
                    # Self-noise floor: independent draws of SAME P(Y | X_sub)
                    d_self = oracle.posterior_sliced_wasserstein(
                        X_sub,
                        X_sub,
                        num_projections=m_proj,
                        num_samples=n_samp,
                        projection_seed=mc_s,
                        sample_seed_1=mc_s + 11,
                        sample_seed_2=mc_s + 33,
                        device=device,
                    )
                    rows.append(
                        {
                            "scenario": sc,
                            "num_projections": m_proj,
                            "num_samples": n_samp,
                            "mc_seed": mc_s,
                            "mean_cross_sw2": float(np.mean(d_mat)),
                            "std_cross_sw2": float(np.std(d_mat)),
                            "mean_self_mc_error": float(np.mean(np.diag(d_self))),
                        }
                    )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "raw" / "mc_oracle_convergence.csv", index=False)
    logger.info("[ABLATION E] Saved mc_oracle_convergence.csv (%d rows).", len(df))
    return df


def aggregate_mvp1_1_raw_outputs(out_dir: Path) -> None:
    """Aggregate per-(scenario, seed) CSV shards into consolidated raw CSV tables."""
    seed_dir = out_dir / "raw" / "seeds"
    raw_dir = out_dir / "raw"
    mappings = [
        ("_per_seed.csv", "per_seed_results.csv"),
        ("_per_query.csv", "per_query_results.csv"),
        ("_weights.csv", "learned_weights.csv"),
        ("_alignment.csv", "oracle_alignment.csv"),
        ("_tau.csv", "tau_sensitivity.csv"),
        ("_hard_topk.csv", "hard_topk_ablation.csv"),
    ]
    for suffix, target in mappings:
        files = sorted(seed_dir.glob(f"*{suffix}"))
        if not files:
            continue
        df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        df.to_csv(raw_dir / target, index=False)


def run_all_mvp1_1_experiments(
    cfg: Dict[str, Any],
    repo_root: Path,
    scenarios: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    force: bool = False,
    out_dir_override: Optional[Path] = None,
    sizes_override: Optional[Dict[str, int]] = None,
    run_ablations: bool = True,
) -> Dict[str, Any]:
    """Run full fault-tolerant DCLF-MVP1.1 experiment suite and write run_manifest.json."""
    out_dir = out_dir_override if out_dir_override is not None else (repo_root / cfg["experiment"]["output_dir"])
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_mvp1_1_logger(log_dir / "experiment.log")

    device = resolve_accelerator(cfg["device"].get("accelerator", "auto"))
    env_info = collect_environment_info(repo_root, device)
    with open(log_dir / "environment.json", "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2)

    start_iso = datetime.now().isoformat(timespec="seconds")
    history_model = build_calibrated_history_model(cfg["data"])
    logger.info(
        "Calibrated SharedHistoryModel | alpha=%.4f | pilot_norm_entropy=%.4f (target=%.2f) | device=%s (%s)",
        history_model.signal_amplitude,
        history_model.pilot_norm_entropy,
        float(cfg["data"].get("target_norm_entropy", 0.50)),
        device,
        env_info["gpu_model"],
    )

    all_scenarios = [k for k, v in cfg["data"]["scenarios"].items() if v.get("enabled", True)]
    target_scenarios = list(scenarios) if scenarios else all_scenarios
    target_seeds = [int(s) for s in (seeds if seeds else cfg["training"]["seeds"])]

    completed_tasks: List[Dict[str, Any]] = []
    failed_tasks: List[Dict[str, Any]] = []

    for sc in target_scenarios:
        for seed in target_seeds:
            try:
                meta = run_single_seed_scenario(
                    scenario_name=sc,
                    seed=seed,
                    cfg=cfg,
                    history_model=history_model,
                    out_dir=out_dir,
                    device=device,
                    logger=logger,
                    force=force,
                    sizes_override=sizes_override,
                    run_ablations=run_ablations,
                )
                completed_tasks.append(meta)
            except Exception as exc:
                tb = traceback.format_exc()
                logger.error("[FAILED] %s | seed=%d | %s\n%s", sc, seed, exc, tb)
                failed_tasks.append(
                    {
                        "scenario": sc,
                        "seed": seed,
                        "error": str(exc),
                        "traceback": tb,
                    }
                )

    aggregate_mvp1_1_raw_outputs(out_dir)

    if run_ablations and len(failed_tasks) == 0:
        try:
            run_mc_oracle_convergence_ablation(cfg, history_model, out_dir, device, logger)
        except Exception as exc:
            logger.error("[ABLATION E FAILED] %s", exc)
            failed_tasks.append({"scenario": "mc_convergence", "seed": -1, "error": str(exc)})

    end_iso = datetime.now().isoformat(timespec="seconds")
    manifest = {
        "experiment_name": cfg["experiment"]["name"],
        "description": cfg["experiment"]["description"],
        "git_commit": env_info["git_commit"],
        "python_version": env_info["python_version"],
        "torch_version": env_info["torch_version"],
        "cuda_runtime_version": env_info["cuda_runtime_version"],
        "gpu_model": env_info["gpu_model"],
        "device_used": env_info["device_used"],
        "calibrated_signal_amplitude": history_model.signal_amplitude,
        "pilot_normalized_posterior_entropy": history_model.pilot_norm_entropy,
        "scenarios": target_scenarios,
        "seeds": target_seeds,
        "start_time": start_iso,
        "end_time": end_iso,
        "completed_count": len(completed_tasks),
        "failed_count": len(failed_tasks),
        "is_complete": len(failed_tasks) == 0 and len(completed_tasks) == len(target_scenarios) * len(target_seeds),
        "failed_tasks": failed_tasks,
        "config": cfg,
    }
    with open(log_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        "Finished DCLF-MVP1.1 run | completed=%d | failed=%d | is_complete=%s",
        manifest["completed_count"],
        manifest["failed_count"],
        manifest["is_complete"],
    )
    return manifest
