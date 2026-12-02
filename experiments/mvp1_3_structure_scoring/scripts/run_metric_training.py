"""Phase 3: Train unified Oracle-supervised metric learning models (M2-M7 + Mean-only-Control)
across all 4 scenarios x 10 seeds (2036-2045) + Validation alpha ablation.

Strictly enforces:
  - Historical M0 (Euclidean) and M1 (MSE-Metric) are NEVER modified or retrained.
  - M2..M7 & Mean-only-Control share identical UnifiedMetricNet architecture, parameter count,
    optimizer (AdamW), batch size, epochs, and unified SharedPairTripletSet.
  - Training pairs & normalization scales use strictly metric_train split; Validation selects
    checkpoints & alpha; Test split NEVER enters training.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_3_structure_scoring/scripts/run_metric_training.py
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
from experiments.mvp1_3_structure_scoring.src.metric.metric_model import (
    bundle_to_feature_matrix,
)
from experiments.mvp1_3_structure_scoring.src.metric.metric_training import (
    train_unified_metric,
)
from experiments.mvp1_3_structure_scoring.src.metric.pair_sampler import (
    build_shared_pair_triplet_set,
)
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior import (
    AnalyticPosteriorModel,
)
from experiments.mvp1_3_structure_scoring.src.scoring.score_normalization import (
    fit_median_positive_scale,
    normalize_divergence,
)
from experiments.mvp1_3_structure_scoring.src.utils.hashing import (
    collect_tree_hashes,
    run_git_cmd,
)
from experiments.mvp1_3_structure_scoring.src.utils.reproducibility import (
    load_mvp1_3_configs,
    resolve_device,
    setup_logger,
)


LEARNED_METHOD_TO_TARGET = {
    "es_metric": "es",
    "vs_metric": "vs",
    "tw_metric": "tw",
    "es_vs_metric": "es_vs",
    "es_tw_metric": "es_tw",
    "fcdm": "fcdm",
    "mean_only_control": "mean_only",
}


def compute_conditional_mean_sq_div(q: np.ndarray, comp_means: np.ndarray) -> np.ndarray:
    """Exact squared Euclidean distance between posterior conditional means ||mu(X_i) - mu(X_j)||_2^2."""
    mu = np.asarray(q, dtype=np.float64) @ np.asarray(comp_means, dtype=np.float64)  # (N, D_Y)
    n2 = np.sum(mu ** 2, axis=1)
    return np.maximum(n2[:, None] + n2[None, :] - 2.0 * (mu @ mu.T), 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DCLF-MVP-1.3 unified metric learning methods")
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-alpha-ablation", action="store_true")
    args = parser.parse_args()

    mod_root = REPO_ROOT / "experiments" / "mvp1_3_structure_scoring"
    cfgs = load_mvp1_3_configs(mod_root / "config")
    exp_cfg = cfgs["experiment"]["experiment"]
    score_cfg = cfgs["scoring"]["scoring"]
    metric_cfg = cfgs["metric"]["metric"]

    with open(REPO_ROOT / exp_cfg["mvp1_1_config"], "r", encoding="utf-8") as f:
        mvp1_1_cfg = yaml.safe_load(f)

    out_dir = REPO_ROOT / exp_cfg["output_dir"]
    oracle_dir = out_dir / "oracle"
    train_dir = out_dir / "metric_training"
    ckpt_dir = train_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("mvp1_3_train", out_dir / "logs" / "metric_training.log")

    device = resolve_device(prefer_gpu=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "CPU"

    scenarios = args.scenarios if args.scenarios else list(exp_cfg["scenarios"])
    seeds = args.seeds if args.seeds else [int(s) for s in exp_cfg["seeds"]]
    methods_to_train = [m for m in metric_cfg["methods"] if m in LEARNED_METHOD_TO_TARGET] + list(
        metric_cfg.get("auxiliary_controls", [])
    )
    use_stft = bool(metric_cfg["architecture"].get("use_stft_features", True))
    ps_cfg = metric_cfg["pair_sampling"]

    logger.info("=" * 74)
    logger.info("DCLF-MVP-1.3 Phase 3 Metric Training | Device=%s (%s)", device, gpu_name)
    logger.info("Scenarios=%s | Seeds=%s | Learned methods=%s", scenarios, seeds, methods_to_train)
    logger.info("=" * 74)

    hm = build_calibrated_history_model(mvp1_1_cfg["data"])
    post_model = AnalyticPosteriorModel(hm)

    t_all = time.perf_counter()
    summary_rows: List[Dict[str, Any]] = []
    alpha_rows: List[Dict[str, Any]] = []

    for sc in scenarios:
        gen = create_mvp1_3_generator(sc, mvp1_1_cfg["data"], hm)
        engine = load_cached_engine(gen, score_cfg, oracle_dir, device)

        for seed_idx, seed in enumerate(seeds):
            t_seed = time.perf_counter()
            splits = generate_mvp1_1_splits(gen, mvp1_1_cfg["data"], seed=seed)
            # Fit feature standardizer strictly on Reference split (matches MVP-1.1/1.2)
            extractor = MVP11FeatureExtractor(mvp1_1_cfg["features"])
            _ = extractor.fit_transform(splits["reference"].histories)
            tr_bundle = extractor.transform(splits["metric_train"].histories)
            va_bundle = extractor.transform(splits["validation"].histories)

            X_tr = bundle_to_feature_matrix(tr_bundle, use_stft=use_stft)
            X_va = bundle_to_feature_matrix(va_bundle, use_stft=use_stft)

            # Exact posterior probabilities strictly on metric_train & validation splits
            q_tr = post_model.posterior_prob(splits["metric_train"].histories)
            q_va = post_model.posterior_prob(splits["validation"].histories)

            tr_base = engine.compute_base_divergences(q_tr, q_tr, same_inputs=True, include_qs=False)
            va_base = engine.compute_base_divergences(q_va, q_va, same_inputs=True, include_qs=False)
            train_scales = engine.fit_train_scales(tr_base)

            tr_targets = engine.build_all_normalized_and_combined(tr_base, train_scales)
            va_targets = engine.build_all_normalized_and_combined(va_base, train_scales)

            # Auxiliary Mean-only target (normalized strictly on Train)
            d_mean_tr = compute_conditional_mean_sq_div(q_tr, gen.component_means)
            d_mean_va = compute_conditional_mean_sq_div(q_va, gen.component_means)
            s_mean = fit_median_positive_scale(d_mean_tr)
            tr_targets["mean_only"] = normalize_divergence(d_mean_tr, s_mean)
            va_targets["mean_only"] = normalize_divergence(d_mean_va, s_mean)

            # Unified stratified pair & triplet IDs shared identically across ALL methods
            # Stratify using FCDM (or ES) training divergence quantiles strictly on Train/Val
            strat_tr = tr_targets["fcdm"] if np.max(tr_targets["fcdm"]) > 0 else tr_targets["es"]
            strat_va = va_targets["fcdm"] if np.max(va_targets["fcdm"]) > 0 else va_targets["es"]
            pt_tr = build_shared_pair_triplet_set(
                strat_tr,
                n_pairs=int(ps_cfg["pairs_per_epoch"]),
                n_triplets=int(ps_cfg["triplets_per_epoch"]),
                positive_fraction=float(ps_cfg["positive_fraction"]),
                seed=int(seed) + int(ps_cfg["sampler_seed_offset"]),
            )
            pt_va = build_shared_pair_triplet_set(
                strat_va,
                n_pairs=int(ps_cfg["val_pairs"]),
                n_triplets=int(ps_cfg["val_triplets"]),
                positive_fraction=float(ps_cfg["positive_fraction"]),
                seed=int(seed) + int(ps_cfg["sampler_seed_offset"]) + 500,
            )

            # Optional Validation alpha sensitivity ablation on seed 2036 (Section 8.2)
            if (not args.skip_alpha_ablation) and seed_idx == 0:
                for m_ab in ("es_metric", "fcdm"):
                    tkey = LEARNED_METHOD_TO_TARGET[m_ab]
                    for alpha_v in metric_cfg["training"]["rank_loss_alpha_grid"]:
                        res_ab = train_unified_metric(
                            method_name=m_ab,
                            X_train=X_tr,
                            X_val=X_va,
                            D_train_norm=tr_targets[tkey],
                            D_val_norm=va_targets[tkey],
                            train_pt=pt_tr,
                            val_pt=pt_va,
                            metric_cfg=metric_cfg,
                            seed=seed,
                            device=device,
                            alpha_override=float(alpha_v),
                        )
                        alpha_rows.append(
                            {
                                "scenario": sc,
                                "seed": seed,
                                "method": m_ab,
                                "alpha": float(alpha_v),
                                "best_epoch": res_ab.best_epoch,
                                "best_val_loss": res_ab.best_val_loss,
                                "elapsed_sec": res_ab.elapsed_sec,
                            }
                        )

            # Train all 6 primary learned methods + auxiliary Mean-only-Control
            for m_name in methods_to_train:
                ckpt_path = ckpt_dir / f"{sc}_seed{seed}_{m_name}.pt"
                tkey = LEARNED_METHOD_TO_TARGET[m_name]
                if ckpt_path.exists() and not args.force:
                    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    summary_rows.append(
                        {
                            "scenario": sc,
                            "seed": seed,
                            "method": m_name,
                            "target_score": tkey,
                            "num_parameters": int(payload["num_parameters"]),
                            "best_epoch": int(payload["best_epoch"]),
                            "best_val_loss": float(payload["best_val_loss"]),
                            "alpha_used": float(payload["alpha_used"]),
                            "n_train_pairs": int(payload["n_train_pairs"]),
                            "n_train_triplets": int(payload["n_train_triplets"]),
                            "elapsed_sec": float(payload["elapsed_sec"]),
                        }
                    )
                    continue

                res = train_unified_metric(
                    method_name=m_name,
                    X_train=X_tr,
                    X_val=X_va,
                    D_train_norm=tr_targets[tkey],
                    D_val_norm=va_targets[tkey],
                    train_pt=pt_tr,
                    val_pt=pt_va,
                    metric_cfg=metric_cfg,
                    seed=seed,
                    device=device,
                )
                torch.save(
                    {
                        "scenario": sc,
                        "seed": seed,
                        "method": m_name,
                        "target_score": tkey,
                        "input_dim": int(X_tr.shape[1]),
                        "hidden_dim": int(metric_cfg["architecture"]["hidden_dim"]),
                        "embedding_dim": int(metric_cfg["architecture"]["embedding_dim"]),
                        "dropout": float(metric_cfg["architecture"].get("dropout", 0.0)),
                        "num_parameters": res.num_parameters,
                        "best_epoch": res.best_epoch,
                        "best_val_loss": res.best_val_loss,
                        "alpha_used": res.alpha_used,
                        "n_train_pairs": res.n_train_pairs,
                        "n_train_triplets": res.n_train_triplets,
                        "elapsed_sec": res.elapsed_sec,
                        "train_scales": train_scales,
                        "state_dict": res.state_dict,
                        "history": res.history,
                    },
                    ckpt_path,
                )
                summary_rows.append(
                    {
                        "scenario": sc,
                        "seed": seed,
                        "method": m_name,
                        "target_score": tkey,
                        "num_parameters": res.num_parameters,
                        "best_epoch": res.best_epoch,
                        "best_val_loss": res.best_val_loss,
                        "alpha_used": res.alpha_used,
                        "n_train_pairs": res.n_train_pairs,
                        "n_train_triplets": res.n_train_triplets,
                        "elapsed_sec": res.elapsed_sec,
                    }
                )

            logger.info(
                "[TRAIN DONE] %s | seed=%d | %.1fs | scales(ES=%.4f, VS=%.4f, TW=%.4f)",
                sc,
                seed,
                time.perf_counter() - t_seed,
                train_scales.get("es", 0.0),
                train_scales.get("vs", 0.0),
                train_scales.get("tw", 0.0),
            )

    pd.DataFrame(summary_rows).to_csv(train_dir / "training_summary.csv", index=False)
    if alpha_rows:
        pd.DataFrame(alpha_rows).to_csv(train_dir / "alpha_ablation.csv", index=False)

    total_sec = time.perf_counter() - t_all
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    manifest = {
        "stage": "Phase 3 Metric Training",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": run_git_cmd(REPO_ROOT, ["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_commit": run_git_cmd(REPO_ROOT, ["rev-parse", "HEAD"]),
        "device": str(device),
        "gpu_name": gpu_name,
        "total_elapsed_sec": round(total_sec, 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "peak_gpu_mb": round(peak_gpu_mb, 2),
        "n_models_trained": len(summary_rows),
        "source_sha256": collect_tree_hashes(mod_root, REPO_ROOT, ["config/*.yaml", "src/**/*.py", "scripts/*.py"]),
    }
    with open(out_dir / "logs" / "training_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        "Phase 3 Training finished (%d checkpoints) in %.1fs | Peak RSS=%.1fMB | Peak GPU=%.1fMB",
        len(summary_rows),
        total_sec,
        peak_rss_mb,
        peak_gpu_mb,
    )


if __name__ == "__main__":
    main()
