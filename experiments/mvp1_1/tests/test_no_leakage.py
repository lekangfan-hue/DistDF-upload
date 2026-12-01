"""Strict anti-leakage tests for DCLF-MVP1.1."""

from __future__ import annotations

import inspect
import numpy as np
import pytest
import torch

from experiments.mvp1_1.src.data_generators import (
    build_calibrated_history_model,
    create_scenario_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_1.src.experiment_runner import load_mvp1_1_config
from experiments.mvp1_1.src.feature_extractor import MVP11FeatureExtractor
from experiments.mvp1_1.src.metric_methods import (
    compute_full_softmax_weights,
    select_best_tau_on_validation,
    train_diagonal_metric,
)


def test_train_diagonal_metric_signature_has_no_latent_or_oracle_or_test_params():
    sig = inspect.signature(train_diagonal_metric)
    forbidden = {"states", "z", "oracle", "posterior", "test_bundle", "test_futures"}
    assert forbidden.isdisjoint(set(sig.parameters.keys()))


def test_disjoint_episode_ids_and_self_overlap_raises():
    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    gen = create_scenario_generator("scenario_c_correlation", cfg["data"], hm)
    splits = generate_mvp1_1_splits(
        gen, cfg["data"], seed=2036, sizes_override={"metric_train": 30, "reference": 25, "validation": 20, "test": 20}
    )
    all_ids = (
        splits["metric_train"].episode_ids
        + splits["reference"].episode_ids
        + splits["validation"].episode_ids
        + splits["test"].episode_ids
    )
    assert len(all_ids) == len(set(all_ids))

    # Passing overlapping episode IDs must raise ValueError
    with pytest.raises(ValueError, match="Data leakage"):
        compute_full_softmax_weights(
            np.ones((2, 25)),
            tau=0.2,
            query_episode_ids=["q0", splits["reference"].episode_ids[0]],
            ref_episode_ids=splits["reference"].episode_ids,
        )


def test_models_and_val_selection_invariant_to_test_and_latent_states():
    cfg = load_mvp1_1_config("experiments/mvp1_1/config/mvp1_1.yaml")
    hm = build_calibrated_history_model(cfg["data"])
    gen = create_scenario_generator("scenario_b_variance", cfg["data"], hm)
    splits = generate_mvp1_1_splits(
        gen, cfg["data"], seed=2036, sizes_override={"metric_train": 40, "reference": 30, "validation": 20, "test": 20}
    )

    ext1 = MVP11FeatureExtractor(cfg["features"])
    ref1 = ext1.fit_transform(splits["reference"].histories)
    tr1 = ext1.transform(splits["metric_train"].histories)
    va1 = ext1.transform(splits["validation"].histories)

    short_cfg = dict(cfg["training"])
    short_cfg["max_epochs"] = 6
    mse1 = train_diagonal_metric("mse", ref1, splits["reference"].futures, tr1, splits["metric_train"].futures, va1, splits["validation"].futures, short_cfg, seed=2036, accelerator="cpu")
    es1 = train_diagonal_metric("es", ref1, splits["reference"].futures, tr1, splits["metric_train"].futures, va1, splits["validation"].futures, short_cfg, seed=2036, accelerator="cpu")

    # Dramatically corrupt Test split and ALL latent states z
    splits["test"].histories[:] = 9999.0
    splits["test"].futures[:] = -9999.0
    splits["metric_train"].states[:] = 0
    splits["reference"].states[:] = 0
    splits["validation"].states[:] = 0
    splits["test"].states[:] = 0

    ext2 = MVP11FeatureExtractor(cfg["features"])
    ref2 = ext2.fit_transform(splits["reference"].histories)
    tr2 = ext2.transform(splits["metric_train"].histories)
    va2 = ext2.transform(splits["validation"].histories)

    mse2 = train_diagonal_metric("mse", ref2, splits["reference"].futures, tr2, splits["metric_train"].futures, va2, splits["validation"].futures, short_cfg, seed=2036, accelerator="cpu")
    es2 = train_diagonal_metric("es", ref2, splits["reference"].futures, tr2, splits["metric_train"].futures, va2, splits["validation"].futures, short_cfg, seed=2036, accelerator="cpu")

    assert np.allclose(mse1.params["p_t"], mse2.params["p_t"], atol=1e-7)
    assert np.allclose(es1.params["p_f"], es2.params["p_f"], atol=1e-7)
    assert es1.params["lambda_t"] == pytest.approx(es2.params["lambda_t"], abs=1e-7)
