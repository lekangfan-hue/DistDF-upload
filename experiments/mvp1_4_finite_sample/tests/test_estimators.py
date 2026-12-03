"""Unit tests #1-#6: ES, VS, QS, TWCRPS finite-sample estimators & mathematical properties."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.mvp1_3_structure_scoring.src.scoring.energy_score import (
    energy_score_divergence_matrix,
    precompute_component_es_matrix_qmc,
)
from experiments.mvp1_3_structure_scoring.src.scoring.quantile_score import (
    quantile_score_divergence_matrix,
)
from experiments.mvp1_3_structure_scoring.src.scoring.tail_weighted_crps import (
    build_twcrps_quadrature,
    twcrps_divergence_matrix,
)
from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import (
    build_variogram_pairs,
    precompute_component_variogram_moments,
    variogram_score_divergence_matrix,
)
from experiments.mvp1_4_finite_sample.src.estimators.cross_fitting import (
    build_kfold_splits,
    cross_fitted_per_tau_divergence_batch,
    empirical_quantiles_linear_torch,
)
from experiments.mvp1_4_finite_sample.src.estimators.energy_estimator import (
    energy_distance_u_stat_single,
    estimate_energy_nested_batch,
)
from experiments.mvp1_4_finite_sample.src.estimators.quantile_estimator import (
    estimate_quantile_nested_batch,
)
from experiments.mvp1_4_finite_sample.src.estimators.tail_crps_estimator import (
    estimate_qs_and_twcrps_joint_nested_batch,
    estimate_twcrps_nested_batch,
)
from experiments.mvp1_4_finite_sample.src.estimators.variogram_estimator import (
    estimate_variogram_nested_batch,
    variogram_divergence_unbiased_single,
)


class _ToyTwoStateGenerator:
    """Lightweight analytic 2-state Gaussian / Student-t generator for fast exact mathematical tests."""

    scenario_name = "toy_test"

    def __init__(self, H: int = 8, C_Y: int = 2):
        self.H = H
        self.C_Y = C_Y
        self.D_Y = H * C_Y
        self.n_states = 2
        self.component_means = np.zeros((2, self.D_Y), dtype=np.float64)
        self.component_means[1] = 0.6  # clear mean shift
        cov0 = np.eye(self.D_Y, dtype=np.float64)
        # AR(1)-like covariance for state 1 with larger variance
        idx = np.arange(self.D_Y)
        cov1 = 1.8 * (0.5 ** np.abs(idx[:, None] - idx[None, :]))
        self.component_covs = np.stack([cov0, cov1], axis=0)
        self.component_chols = np.stack([np.linalg.cholesky(cov0), np.linalg.cholesky(cov1)], axis=0)
        self.component_nus = [None, None]


def _draw_gaussian(mean: np.ndarray, chol: np.ndarray, shape_prefix, rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((*shape_prefix, len(mean)))
    return z @ chol.T + mean


def test_01_es_u_stat_converges_to_oracle_and_matches_single():
    """Test #1: ES U-statistic matches single-pair formula to machine precision and converges to Oracle."""
    gen = _ToyTwoStateGenerator(H=4, C_Y=2)
    es_orc = precompute_component_es_matrix_qmc(
        gen, power_levels=[12, 14], n_scrambles=2, beta=1.0, batch_size=4096, seed=101, device=torch.device("cpu")
    )
    q0 = np.array([[1.0, 0.0]])
    q1 = np.array([[0.0, 1.0]])
    d_oracle = float(energy_score_divergence_matrix(q0, q1, es_orc.G_matrix)[0][0, 0])

    rng = np.random.default_rng(2026)
    # 120 independent replicates at n=128
    yp = _draw_gaussian(gen.component_means[0], gen.component_chols[0], (120, 128), rng)
    yq = _draw_gaussian(gen.component_means[1], gen.component_chols[1], (120, 128), rng)
    res = estimate_energy_nested_batch(
        torch.as_tensor(yp), torch.as_tensor(yq), sample_sizes=[1, 8, 32, 128], beta=1.0, batch_pairs=40
    )
    # Exact match with single-pair reference for pair 0 at n=32 and n=1
    ref_32, unb_32 = energy_distance_u_stat_single(yp[0, :32], yq[0, :32], beta=1.0)
    ref_1, unb_1 = energy_distance_u_stat_single(yp[0, :1], yq[0, :1], beta=1.0)
    assert unb_32 and not unb_1
    assert res.is_unbiased_by_n[32] and not res.is_unbiased_by_n[1]
    assert abs(res.u_stat_by_n[32][0] - ref_32) < 1e-12
    assert abs(res.u_stat_by_n[1][0] - ref_1) < 1e-12

    # Unbiased expectation across replicates matches QMC Oracle within 3 SE
    est_mean = float(np.mean(res.u_stat_by_n[128]))
    est_se = float(np.std(res.u_stat_by_n[128], ddof=1) / np.sqrt(120))
    assert abs(est_mean - d_oracle) < 3.5 * est_se + 5.0 * float(np.max(es_orc.G_std_err))


def test_02_es_variance_decreases_with_sample_size():
    """Test #2: ES estimation variance strictly decreases as sample size increases from 4 -> 16 -> 64 -> 256."""
    gen = _ToyTwoStateGenerator(H=4, C_Y=2)
    rng = np.random.default_rng(2027)
    yp = _draw_gaussian(gen.component_means[0], gen.component_chols[0], (150, 256), rng)
    yq = _draw_gaussian(gen.component_means[1], gen.component_chols[1], (150, 256), rng)
    res = estimate_energy_nested_batch(
        torch.as_tensor(yp), torch.as_tensor(yq), sample_sizes=[4, 16, 64, 256], beta=1.0
    )
    vars_n = [float(np.var(res.u_stat_by_n[n], ddof=1)) for n in (4, 16, 64, 256)]
    assert vars_n[0] > vars_n[1] > vars_n[2] > vars_n[3]


def test_03_vs_unbiased_correction_matches_analytic_expectation():
    """Test #3: VS unbiased variance-corrected estimator matches exact analytic D_VS in expectation."""
    gen = _ToyTwoStateGenerator(H=8, C_Y=2)
    spec = build_variogram_pairs(H=8, C_Y=2, temporal_lags=(1, 2, 4), normalize_per_lag=True)
    comp_m = precompute_component_variogram_moments(gen, spec, p=1.0)
    d_oracle = float(variogram_score_divergence_matrix(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]), comp_m, spec.weights)[0][0, 0])

    rng = np.random.default_rng(2028)
    n_rep = 400
    yp = _draw_gaussian(gen.component_means[0], gen.component_chols[0], (n_rep, 16), rng)
    yq = _draw_gaussian(gen.component_means[1], gen.component_chols[1], (n_rep, 16), rng)

    res = estimate_variogram_nested_batch(torch.as_tensor(yp), torch.as_tensor(yq), [1, 4, 16], spec, p=1.0)
    ref_16, unb_16 = variogram_divergence_unbiased_single(yp[0, :16], yq[0, :16], spec, p=1.0)
    assert unb_16 and abs(res.u_stat_by_n[16][0] - ref_16) < 1e-12
    assert not res.is_unbiased_by_n[1]

    # At small n=4, unbiased estimator has zero bias while V-stat has large positive bias!
    mean_u4 = float(np.mean(res.u_stat_by_n[4]))
    se_u4 = float(np.std(res.u_stat_by_n[4], ddof=1) / np.sqrt(n_rep))
    mean_v4 = float(np.mean(res.v_stat_by_n[4]))
    assert abs(mean_u4 - d_oracle) < 3.5 * se_u4
    assert mean_v4 - d_oracle > 5.0 * se_u4


def test_04_qs_cross_fitting_no_overlap_and_extreme_flag():
    """Test #4: QS cross-fitting strictly enforces zero train/eval overlap and extreme quantile min_fit=200 rule."""
    for n, k in [(2, 2), (4, 2), (8, 4), (16, 8), (256, 8)]:
        spec = build_kfold_splits(n, k)
        covered = []
        for fit_idx, eval_idx in spec.folds:
            assert np.intersect1d(fit_idx, eval_idx).size == 0
            assert len(fit_idx) + len(eval_idx) == n
            covered.append(eval_idx)
        assert np.array_equal(np.sort(np.concatenate(covered)), np.arange(n))
        if n == 256:
            assert spec.fit_size_min == 224 >= 200

    # Verify linear quantile implementation matches NumPy exactly
    rng = np.random.default_rng(99)
    arr = rng.standard_normal((5, 37, 4))
    taus = np.array([0.05, 0.10, 0.50, 0.90, 0.95], dtype=np.float64)
    q_torch = empirical_quantiles_linear_torch(torch.as_tensor(arr), torch.as_tensor(taus)).numpy()
    q_np = np.transpose(np.quantile(arr, taus, axis=1, method="linear"), (1, 0, 2))
    assert np.max(np.abs(q_torch - q_np)) < 1e-13

    # Verify extreme quantile reliability flag
    y_p = torch.as_tensor(rng.standard_normal((4, 256, 4)))
    y_q = torch.as_tensor(rng.standard_normal((4, 256, 4)))
    qs_out = estimate_quantile_nested_batch(y_p, y_q, sample_sizes=[1, 64, 256], extreme_min_fit_samples=200)
    assert not qs_out.is_cross_fitted_by_n[1]
    assert qs_out.is_cross_fitted_by_n[64] and not qs_out.extreme_reliable_by_n[64]
    assert qs_out.is_cross_fitted_by_n[256] and qs_out.extreme_reliable_by_n[256]


def test_05_twcrps_matches_oracle_quadrature_and_kappa_linearity():
    """Test #5: Cross-fitted TWCRPS matches analytic Oracle TWCRPS and satisfies exact kappa linearity."""
    gen = _ToyTwoStateGenerator(H=4, C_Y=2)
    quad4 = build_twcrps_quadrature(tail_threshold=0.10, kappa=4.0, nodes_per_interval=32)
    quad8 = build_twcrps_quadrature(tail_threshold=0.10, kappa=8.0, nodes_per_interval=32)
    q0 = np.array([[1.0, 0.0]])
    q1 = np.array([[0.0, 1.0]])
    orc_tw4 = twcrps_divergence_matrix(q0, q1, gen, quad=quad4)
    orc_tw8 = twcrps_divergence_matrix(q0, q1, gen, quad=quad8)
    d4 = float(orc_tw4.divergence[0, 0])
    d8 = float(orc_tw8.divergence[0, 0])

    rng = np.random.default_rng(2029)
    n_rep = 80
    yp = _draw_gaussian(gen.component_means[0], gen.component_chols[0], (n_rep, 256), rng)
    yq = _draw_gaussian(gen.component_means[1], gen.component_chols[1], (n_rep, 256), rng)

    tw_out = estimate_twcrps_nested_batch(torch.as_tensor(yp), torch.as_tensor(yq), [256], quad=quad4, kappa_aux=[1.0, 2.0, 8.0])
    # Exact decomposition identity: total == lower + body + upper
    recomp = tw_out.tw_lower_by_n[256] + tw_out.tw_body_by_n[256] + tw_out.tw_upper_by_n[256]
    assert np.max(np.abs(tw_out.tw_total_by_n[256] - recomp)) < 1e-13

    # Exact kappa=8 match against direct quadrature at kappa=8
    tw_out_direct8 = estimate_twcrps_nested_batch(torch.as_tensor(yp), torch.as_tensor(yq), [256], quad=quad8, kappa_aux=[])
    assert np.max(np.abs(tw_out.tw_kappa_by_n[256][8.0] - tw_out_direct8.tw_total_by_n[256])) < 1e-13

    # Convergence to analytic Oracle within tolerance
    mean_4 = float(np.mean(tw_out.tw_total_by_n[256]))
    se_4 = float(np.std(tw_out.tw_total_by_n[256], ddof=1) / np.sqrt(n_rep))
    mean_8 = float(np.mean(tw_out.tw_kappa_by_n[256][8.0]))
    se_8 = float(np.std(tw_out.tw_kappa_by_n[256][8.0], ddof=1) / np.sqrt(n_rep))
    assert abs(mean_4 - d4) < 4.0 * se_4 + 0.015
    assert abs(mean_8 - d8) < 4.0 * se_8 + 0.03


def test_06_identical_distributions_near_zero_all_four_scores():
    """Test #6: When P == Q, all four unbiased/cross-fitted estimators have expectation 0 within statistical SE."""
    gen = _ToyTwoStateGenerator(H=4, C_Y=2)
    spec = build_variogram_pairs(H=4, C_Y=2, temporal_lags=(1, 2), normalize_per_lag=True)
    quad = build_twcrps_quadrature(tail_threshold=0.10, kappa=4.0, nodes_per_interval=16)

    rng = np.random.default_rng(2030)
    n_rep = 200
    yp = torch.as_tensor(_draw_gaussian(gen.component_means[0], gen.component_chols[0], (n_rep, 32), rng))
    yq = torch.as_tensor(_draw_gaussian(gen.component_means[0], gen.component_chols[0], (n_rep, 32), rng))

    es_out = estimate_energy_nested_batch(yp, yq, [32])
    vs_out = estimate_variogram_nested_batch(yp, yq, [32], spec)
    qs_out, tw_out = estimate_qs_and_twcrps_joint_nested_batch(yp, yq, [32], quad=quad)

    for name, arr in [
        ("es", es_out.u_stat_by_n[32]),
        ("vs", vs_out.u_stat_by_n[32]),
        ("qs", qs_out.qs_primary_by_n[32]),
        ("tw", tw_out.tw_total_by_n[32]),
    ]:
        m = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / np.sqrt(n_rep))
        assert abs(m) < 3.5 * se + 1e-12, f"{name} non-zero bias under P==Q: mean={m:.4e}, se={se:.4e}"
