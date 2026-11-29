"""Unit tests for time-domain and STFT feature extraction."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_generators import create_generator, generate_dataset_splits
from src.experiment_runner import load_config
from src.feature_extractor import TimeFrequencyFeatureExtractor


def test_reference_standardization_and_no_per_window_norm():
    cfg = load_config("experiment_config.yaml")
    gen = create_generator("dataset_a_trend", cfg["data"])
    splits = generate_dataset_splits(
        gen, cfg["data"], seed=2026, sizes_override={"reference": 50, "metric_train": 10, "validation": 10, "test": 10}
    )

    ext = TimeFrequencyFeatureExtractor(cfg["features"])
    with pytest.raises(RuntimeError):
        ext.transform(splits["test"].histories)

    ref_bundle = ext.fit_transform(splits["reference"].histories)
    assert ref_bundle.time_features.shape == (50, 64 * 2)
    assert np.allclose(ref_bundle.time_features.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(ref_bundle.time_features.std(axis=0), 1.0, atol=1e-4)

    # Shifting a single test window by +10 must change its standardized time features
    # (proves no per-window mean/std normalization is applied)
    x_orig = splits["test"].histories[:2].copy()
    x_shift = x_orig + 10.0
    f_orig = ext.transform(x_orig)
    f_shift = ext.transform(x_shift)
    assert np.mean(np.abs(f_shift.time_features - f_orig.time_features)) > 1.0


def test_stft_feature_is_phase_invariant_on_sign_flip():
    cfg = load_config("experiment_config.yaml")
    ext = TimeFrequencyFeatureExtractor(cfg["features"])

    t = np.arange(64, dtype=np.float32)
    x1 = np.stack([np.sin(2 * np.pi * 0.125 * t), np.cos(2 * np.pi * 0.125 * t)], axis=-1)
    x2 = -x1  # 180-degree phase shift
    x_ref = np.stack([x1, x2, 0.5 * x1, -0.5 * x1], axis=0)

    bundle = ext.fit_transform(x_ref)
    # Time features differ strongly, but log1p STFT magnitude is identical for x1 and -x1
    assert np.linalg.norm(bundle.time_features[0] - bundle.time_features[1]) > 1.0
    assert np.allclose(bundle.freq_features[0], bundle.freq_features[1], atol=1e-5)
