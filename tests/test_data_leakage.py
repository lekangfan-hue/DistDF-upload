"""Strict data-leakage verification tests across splits, feature fitting, and metric training."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_generators import create_generator, generate_dataset_splits
from src.experiment_runner import load_config
from src.feature_extractor import TimeFrequencyFeatureExtractor
from src.metric_learning import train_future_score_metric
from src.neighborhood import build_knn_neighborhood


def test_disjoint_episode_ids_across_all_splits():
    cfg = load_config("experiment_config.yaml")
    for ds in ["dataset_a_trend", "dataset_b_frequency", "dataset_c_heteroscedastic"]:
        gen = create_generator(ds, cfg["data"])
        splits = generate_dataset_splits(
            gen, cfg["data"], seed=2026, sizes_override={"reference": 40, "metric_train": 30, "validation": 20, "test": 20}
        )
        all_ids = (
            splits["reference"].episode_ids
            + splits["metric_train"].episode_ids
            + splits["validation"].episode_ids
            + splits["test"].episode_ids
        )
        assert len(all_ids) == len(set(all_ids))


def test_query_self_in_reference_raises_leakage_error():
    dists = np.ones((5, 10))
    ref_ids = [f"ep_{i}" for i in range(10)]
    leaked_query_ids = ["q_0", "ep_3", "q_2", "q_3", "q_4"]

    with pytest.raises(ValueError, match="Data leakage"):
        build_knn_neighborhood(dists, k=3, tau=0.5, query_episode_ids=leaked_query_ids, ref_episode_ids=ref_ids)


def test_feature_scaler_and_metric_training_invariant_to_test_split():
    cfg = load_config("experiment_config.yaml")
    gen = create_generator("dataset_a_trend", cfg["data"])
    splits = generate_dataset_splits(
        gen, cfg["data"], seed=2026, sizes_override={"reference": 50, "metric_train": 30, "validation": 20, "test": 20}
    )

    ext1 = TimeFrequencyFeatureExtractor(cfg["features"])
    ref1 = ext1.fit_transform(splits["reference"].histories)
    tr1 = ext1.transform(splits["metric_train"].histories)
    val1 = ext1.transform(splits["validation"].histories)

    # Corrupt test histories and futures dramatically
    splits["test"].histories[:] = 9999.0
    splits["test"].futures[:] = -9999.0

    ext2 = TimeFrequencyFeatureExtractor(cfg["features"])
    ref2 = ext2.fit_transform(splits["reference"].histories)
    tr2 = ext2.transform(splits["metric_train"].histories)
    val2 = ext2.transform(splits["validation"].histories)

    assert np.array_equal(ext1.time_mean_, ext2.time_mean_)
    assert np.array_equal(ext1.freq_std_, ext2.freq_std_)

    short_cfg = dict(cfg["metric_learning"])
    short_cfg["epochs"] = 8
    res1 = train_future_score_metric(
        ref1,
        splits["reference"].futures,
        tr1,
        splits["metric_train"].futures,
        val1,
        splits["validation"].futures,
        k=10,
        train_cfg=short_cfg,
        seed=2026,
        preferred_device="cpu",
        ref_episode_ids=splits["reference"].episode_ids,
        train_episode_ids=splits["metric_train"].episode_ids,
        val_episode_ids=splits["validation"].episode_ids,
    )
    res2 = train_future_score_metric(
        ref2,
        splits["reference"].futures,
        tr2,
        splits["metric_train"].futures,
        val2,
        splits["validation"].futures,
        k=10,
        train_cfg=short_cfg,
        seed=2026,
        preferred_device="cpu",
        ref_episode_ids=splits["reference"].episode_ids,
        train_episode_ids=splits["metric_train"].episode_ids,
        val_episode_ids=splits["validation"].episode_ids,
    )
    assert res1.best_params["lambda_t"] == pytest.approx(res2.best_params["lambda_t"], abs=1e-7)
    assert np.allclose(res1.best_params["p_t"], res2.best_params["p_t"], atol=1e-7)
    assert np.allclose(res1.best_params["p_f"], res2.best_params["p_f"], atol=1e-7)
