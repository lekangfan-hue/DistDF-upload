"""Unit tests #7, #8, #12, #13: Nested prefix consistency, shared samples, reproducibility, RNG stream stability."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
)
from experiments.mvp1_3_structure_scoring.src.scoring.tail_weighted_crps import (
    build_twcrps_quadrature,
)
from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import (
    build_variogram_pairs,
)
from experiments.mvp1_4_finite_sample.src.estimators.energy_estimator import (
    estimate_energy_nested_batch,
)
from experiments.mvp1_4_finite_sample.src.estimators.tail_crps_estimator import (
    estimate_qs_and_twcrps_joint_nested_batch,
)
from experiments.mvp1_4_finite_sample.src.estimators.variogram_estimator import (
    estimate_variogram_nested_batch,
)
from experiments.mvp1_4_finite_sample.src.sampling.monte_carlo_replicates import (
    draw_nested_replicate,
)
from experiments.mvp1_4_finite_sample.src.sampling.nested_sampling import (
    verify_nested_prefix_consistency,
)
from experiments.mvp1_4_finite_sample.src.sampling.posterior_sampler import (
    PosteriorMixtureSampler,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_real_generator(scenario: str = "scenario_d_tails"):
    with open(REPO_ROOT / "experiments/mvp1_1/config/mvp1_1.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    hm = build_calibrated_history_model(cfg["data"])
    return create_mvp1_3_generator(scenario, cfg["data"], hm)


def test_07_nested_sampling_prefix_consistency():
    """Test #7: Every smaller nested prefix is bit-for-bit identical to the leading slice of larger n."""
    gen = _make_real_generator("scenario_d_tails")
    sampler = PosteriorMixtureSampler(gen, device=torch.device("cpu"))
    q_i = np.array([[0.7, 0.1, 0.1, 0.05, 0.05], [0.1, 0.1, 0.6, 0.1, 0.1]], dtype=np.float64)
    q_j = np.array([[0.05, 0.05, 0.1, 0.1, 0.7], [0.2, 0.2, 0.2, 0.2, 0.2]], dtype=np.float64)
    sizes = [1, 2, 4, 8, 16, 32, 64]
    batch = draw_nested_replicate(sampler, q_i, q_j, sizes, replicate_idx=0, base_seed=5555)

    assert verify_nested_prefix_consistency(batch.y_p, sizes)
    assert verify_nested_prefix_consistency(batch.y_q, sizes)
    yp8, yq8 = batch.prefix(8)
    yp32, yq32 = batch.prefix(32)
    assert torch.equal(yp8, yp32[:, :8, :])
    assert torch.equal(yq8, yq32[:, :8, :])


def test_08_all_scores_use_exact_same_samples():
    """Test #8: Computing ES, VS, QS, TWCRPS from a NestedPairSampleBatch consumes identical tensors."""
    gen = _make_real_generator("scenario_b_variance")
    sampler = PosteriorMixtureSampler(gen, device=torch.device("cpu"))
    q_i = np.eye(5, dtype=np.float64)
    q_j = np.roll(np.eye(5, dtype=np.float64), 1, axis=0)
    batch = draw_nested_replicate(sampler, q_i, q_j, [8, 16], replicate_idx=3, base_seed=7777)

    # Snapshot hashes of samples before and after all 4 estimators (no in-place mutation)
    yp_before = batch.y_p.clone()
    yq_before = batch.y_q.clone()
    spec = build_variogram_pairs(H=gen.H, C_Y=gen.C_Y, temporal_lags=(1, 2, 4, 8, 16))
    quad = build_twcrps_quadrature(tail_threshold=0.10, kappa=4.0, nodes_per_interval=16)

    es1 = estimate_energy_nested_batch(batch.y_p, batch.y_q, [8, 16])
    vs1 = estimate_variogram_nested_batch(batch.y_p, batch.y_q, [8, 16], spec)
    qs1, tw1 = estimate_qs_and_twcrps_joint_nested_batch(batch.y_p, batch.y_q, [8, 16], quad=quad)

    assert torch.equal(batch.y_p, yp_before)
    assert torch.equal(batch.y_q, yq_before)
    # Recomputing on explicit prefix(8) matches nested n=8 output identically
    yp8, yq8 = batch.prefix(8)
    es8 = estimate_energy_nested_batch(yp8, yq8, [8])
    vs8 = estimate_variogram_nested_batch(yp8, yq8, [8], spec)
    qs8, tw8 = estimate_qs_and_twcrps_joint_nested_batch(yp8, yq8, [8], quad=quad)
    assert np.allclose(es1.u_stat_by_n[8], es8.u_stat_by_n[8], atol=1e-13)
    assert np.allclose(vs1.u_stat_by_n[8], vs8.u_stat_by_n[8], atol=1e-13)
    assert np.allclose(qs1.qs_primary_by_n[8], qs8.qs_primary_by_n[8], atol=1e-13)
    assert np.allclose(tw1.tw_total_by_n[8], tw8.tw_total_by_n[8], atol=1e-13)


def test_12_reproducibility_same_seed():
    """Test #12: Identical seed yields bit-for-bit identical posterior draws and estimator outputs."""
    gen = _make_real_generator("scenario_d_tails")
    sampler = PosteriorMixtureSampler(gen, device=torch.device("cpu"))
    q_i = np.array([[0.8, 0.05, 0.05, 0.05, 0.05], [0.05, 0.8, 0.05, 0.05, 0.05]], dtype=np.float64)
    q_j = np.array([[0.05, 0.05, 0.05, 0.05, 0.8], [0.05, 0.05, 0.8, 0.05, 0.05]], dtype=np.float64)

    b1 = draw_nested_replicate(sampler, q_i, q_j, [8, 16], replicate_idx=2, base_seed=9191)
    b2 = draw_nested_replicate(sampler, q_i, q_j, [8, 16], replicate_idx=2, base_seed=9191)
    assert torch.equal(b1.y_p, b2.y_p)
    assert torch.equal(b1.y_q, b2.y_q)

    e1 = estimate_energy_nested_batch(b1.y_p, b1.y_q, [8, 16])
    e2 = estimate_energy_nested_batch(b2.y_p, b2.y_q, [8, 16])
    assert np.array_equal(e1.u_stat_by_n[16], e2.u_stat_by_n[16])


def test_13_stability_across_independent_rng_streams():
    """Test #13: Two independent RNG streams produce statistically consistent mean and variance estimates."""
    gen = _make_real_generator("scenario_b_variance")
    sampler = PosteriorMixtureSampler(gen, device=torch.device("cpu"))
    q_i = np.repeat(np.array([[1.0, 0.0, 0.0, 0.0, 0.0]]), 60, axis=0)
    q_j = np.repeat(np.array([[0.0, 0.0, 0.0, 0.0, 1.0]]), 60, axis=0)

    b_s1 = draw_nested_replicate(sampler, q_i, q_j, [32], replicate_idx=0, base_seed=11111)
    b_s2 = draw_nested_replicate(sampler, q_i, q_j, [32], replicate_idx=0, base_seed=99999)
    assert not torch.equal(b_s1.y_p, b_s2.y_p)

    e1 = estimate_energy_nested_batch(b_s1.y_p, b_s1.y_q, [32]).u_stat_by_n[32]
    e2 = estimate_energy_nested_batch(b_s2.y_p, b_s2.y_q, [32]).u_stat_by_n[32]
    se_diff = float(np.sqrt(np.var(e1, ddof=1) / 60 + np.var(e2, ddof=1) / 60))
    assert abs(float(np.mean(e1)) - float(np.mean(e2))) < 3.5 * se_diff
