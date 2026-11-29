"""Unit tests for synthetic non-stationary time-series generators and Oracle samplers."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_generators import create_generator, generate_dataset_splits
from src.experiment_runner import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config("experiment_config.yaml")


@pytest.mark.parametrize(
    "dataset_name",
    ["dataset_a_trend", "dataset_b_frequency", "dataset_c_heteroscedastic"],
)
def test_generator_shapes_and_reproducibility(cfg, dataset_name):
    data_cfg = cfg["data"]
    gen = create_generator(dataset_name, data_cfg)

    sp1 = generate_dataset_splits(
        gen, data_cfg, seed=2026, sizes_override={"reference": 20, "metric_train": 10, "validation": 10, "test": 10}
    )
    sp2 = generate_dataset_splits(
        gen, data_cfg, seed=2026, sizes_override={"reference": 20, "metric_train": 10, "validation": 10, "test": 10}
    )

    for split_name in ["reference", "metric_train", "validation", "test"]:
        assert sp1[split_name].histories.shape[1:] == (data_cfg["history_length"], data_cfg["num_variables"])
        assert sp1[split_name].futures.shape[1:] == (data_cfg["forecast_horizon"], data_cfg["num_variables"])
        assert np.array_equal(sp1[split_name].histories, sp2[split_name].histories)
        assert np.array_equal(sp1[split_name].futures, sp2[split_name].futures)
        assert sp1[split_name].episode_ids == sp2[split_name].episode_ids


def test_dataset_a_future_independent_of_bias(cfg):
    gen = create_generator("dataset_a_trend", cfg["data"])
    c1 = {"bias": [-5.0, 5.0], "slope": 0.10, "var_coeffs": [1.0, -0.6]}
    c2 = {"bias": [5.0, -5.0], "slope": 0.10, "var_coeffs": [1.0, -0.6]}

    f1 = gen.sample_oracle_futures(c1, 64, np.random.default_rng(123))
    f2 = gen.sample_oracle_futures(c2, 64, np.random.default_rng(123))
    assert np.allclose(f1, f2, atol=1e-6)


def test_dataset_b_future_increment_invariant_to_bias(cfg):
    gen = create_generator("dataset_b_frequency", cfg["data"])
    rng = np.random.default_rng(7)
    c1 = gen.sample_latent_parameters(rng)
    c2 = dict(c1)
    c2["bias"] = [b + 10.0 for b in c1["bias"]]

    f1 = gen.sample_oracle_futures(c1, 64, np.random.default_rng(99))
    f2 = gen.sample_oracle_futures(c2, 64, np.random.default_rng(99))
    assert np.allclose(f1, f2, atol=1e-6)


def test_dataset_c_volatility_scales_oracle_dispersion(cfg):
    gen = create_generator("dataset_c_heteroscedastic", cfg["data"])
    c_low = {"bias": [0.0, 0.0], "sigma_start": 0.4, "sigma_end": 0.4, "df_nu": 3.0}
    c_high = {"bias": [0.0, 0.0], "sigma_start": 0.4, "sigma_end": 1.4, "df_nu": 3.0}

    s_low = gen.sample_oracle_futures(c_low, 1000, np.random.default_rng(5))
    s_high = gen.sample_oracle_futures(c_high, 1000, np.random.default_rng(5))
    assert np.std(s_high) > 2.5 * np.std(s_low)
