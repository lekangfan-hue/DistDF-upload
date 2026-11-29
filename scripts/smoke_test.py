#!/usr/bin/env python3
"""End-to-end smoke test for DCLF-MVP1.

Verifies:
    1. All three synthetic non-stationary data generators work properly.
    2. All four distance methods compute valid non-negative distance matrices.
    3. PyTorch Future-score Learned Metric trains cleanly (on GPU if available).
    4. Neighborhood softmax weights are properly normalized and n_eff is valid.
    5. Energy Score and Oracle Sliced Wasserstein-2 (SW2 & SW2^2) work properly.
    6. No data leakage exists across Reference / Metric Train / Validation / Test splits.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generators import create_generator, generate_dataset_splits
from src.distance_metrics import compute_distance_matrix
from src.evaluation_metrics import (
    compute_energy_score_batch,
    compute_neighborhood_quality,
    compute_oracle_sliced_wasserstein2,
)
from src.experiment_runner import load_config
from src.feature_extractor import TimeFrequencyFeatureExtractor
from src.metric_learning import train_future_score_metric
from src.neighborhood import build_knn_neighborhood, select_best_tau_on_validation
from src.oracle_distribution import build_shared_oracle_bundle


def main() -> int:
    t0 = time.perf_counter()
    cfg = load_config(PROJECT_ROOT / "experiment_config.yaml")
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    methods = cfg["evaluation"]["methods"]

    smoke_sizes = {
        "reference": 80,
        "metric_train": 40,
        "validation": 30,
        "test": 30,
    }
    smoke_train_cfg = dict(cfg["metric_learning"])
    smoke_train_cfg["epochs"] = 12
    smoke_train_cfg["early_stopping_patience"] = 8

    print("=== DCLF-MVP1 Smoke Test ===")
    for ds_name in ["dataset_a_trend", "dataset_b_frequency", "dataset_c_heteroscedastic"]:
        gen = create_generator(ds_name, data_cfg)
        splits = generate_dataset_splits(gen, data_cfg, seed=2026, sizes_override=smoke_sizes)

        # Anti-leakage check: all episode IDs disjoint across splits
        all_ids = []
        for sp in splits.values():
            all_ids.extend(sp.episode_ids)
        assert len(all_ids) == len(set(all_ids)), f"Duplicate episode_id in {ds_name}!"

        # Reference-only standardization check
        ext = TimeFrequencyFeatureExtractor(feat_cfg)
        ref_f = ext.fit_transform(splits["reference"].histories)
        tr_f = ext.transform(splits["metric_train"].histories)
        val_f = ext.transform(splits["validation"].histories)
        test_f = ext.transform(splits["test"].histories)

        assert np.all(np.isfinite(ref_f.time_features)) and np.all(np.isfinite(ref_f.freq_features))
        assert np.allclose(ref_f.time_features.mean(axis=0), 0.0, atol=1e-4)

        # Metric learning
        train_res = train_future_score_metric(
            ref_bundle=ref_f,
            ref_futures=splits["reference"].futures,
            train_bundle=tr_f,
            train_futures=splits["metric_train"].futures,
            val_bundle=val_f,
            val_futures=splits["validation"].futures,
            k=15,
            train_cfg=smoke_train_cfg,
            seed=2026,
            preferred_device=cfg["runtime"].get("device", "cuda:0"),
            ref_episode_ids=splits["reference"].episode_ids,
            train_episode_ids=splits["metric_train"].episode_ids,
            val_episode_ids=splits["validation"].episode_ids,
        )
        lp = train_res.best_params
        assert abs(lp["lambda_t"] + lp["lambda_f"] - 1.0) < 1e-6
        assert abs(np.sum(lp["p_t"]) - 1.0) < 1e-6
        assert abs(np.sum(lp["p_f"]) - 1.0) < 1e-6

        # Shared Oracle & projections
        oracle = build_shared_oracle_bundle(
            generator=gen,
            test_latent_params=splits["test"].latent_params,
            num_oracle_samples=64,
            num_projections=32,
            seed=2026,
        )

        method_summary = []
        for m in methods:
            params_m = lp if m == "future_score_learned" else None
            d_val = compute_distance_matrix(m, val_f, ref_f, learned_params=params_m)
            d_test = compute_distance_matrix(m, test_f, ref_f, learned_params=params_m)
            assert np.all(d_test >= 0.0) and np.all(np.isfinite(d_test))

            best_tau, _ = select_best_tau_on_validation(
                d_val,
                splits["validation"].futures,
                splits["reference"].futures,
                k=15,
                tau_candidates=cfg["neighborhood"]["tau_candidates"],
                val_episode_ids=splits["validation"].episode_ids,
                ref_episode_ids=splits["reference"].episode_ids,
            )
            nb = build_knn_neighborhood(
                d_test,
                k=15,
                tau=best_tau,
                query_episode_ids=splits["test"].episode_ids,
                ref_episode_ids=splits["reference"].episode_ids,
            )
            assert np.allclose(nb.weights.sum(axis=1), 1.0, atol=1e-6)
            assert np.all((nb.n_eff >= 1.0 - 1e-6) & (nb.n_eff <= 15.0 + 1e-6))

            nb_fut = splits["reference"].futures[nb.indices]
            sw2, sw2_sq = compute_oracle_sliced_wasserstein2(
                nb_fut, nb.weights, oracle.oracle_samples, oracle.projections, quantile_points=64
            )
            es = compute_energy_score_batch(nb_fut, nb.weights, splits["test"].futures)
            qual = compute_neighborhood_quality(
                nb.indices,
                nb.weights,
                nb_fut,
                oracle.oracle_samples,
                splits["test"].latent_params,
                splits["reference"].latent_params,
                gen,
            )
            assert np.all(np.isfinite(sw2)) and np.all(sw2 >= 0.0)
            assert np.allclose(sw2 ** 2, sw2_sq, atol=1e-6)
            assert np.all(np.isfinite(es))
            assert np.all(np.isfinite(qual["weighted_latent_dist"]))
            method_summary.append(f"{m}: SW2={sw2.mean():.3f}, ES={es.mean():.3f}")

        print(
            f"[PASS] {ds_name} | device={train_res.device_used} | "
            f"lam_t={lp['lambda_t']:.2f}, lam_f={lp['lambda_f']:.2f} | " + " ; ".join(method_summary)
        )

    print(f"=== Smoke Test PASSED in {time.perf_counter() - t0:.2f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
