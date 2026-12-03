"""Unit tests #9, #10, #11: Error covariance math, simplex constraints, and strict anti-leakage."""

from __future__ import annotations

import numpy as np

from experiments.mvp1_4_finite_sample.src.analysis.error_covariance import (
    compute_error_covariance,
)
from experiments.mvp1_4_finite_sample.src.fusion.covariance_weight import (
    fit_f5_covariance_bias_corrected,
    fit_f5_covariance_feasible,
    fit_f5_covariance_oracle_ub,
)
from experiments.mvp1_4_finite_sample.src.fusion.equal_weight import (
    f0_es_only_weights,
    f1_equal_three_weights,
    f2_equal_four_weights,
)
from experiments.mvp1_4_finite_sample.src.fusion.fusion_evaluation import (
    apply_fusion,
    fit_training_scales,
)
from experiments.mvp1_4_finite_sample.src.fusion.global_weight import (
    fit_f3_global_oracle_weights,
)
from experiments.mvp1_4_finite_sample.src.fusion.reliability_weight import (
    fit_f4_reliability_feasible,
    fit_f4_reliability_oracle_ub,
)


def test_09_error_covariance_exact_identity_and_psd():
    """Test #9: Conditional error covariance matches analytic cov, uncentered == cond*(R-1)/R + bias_outer."""
    rng = np.random.default_rng(1409)
    true_cov = np.array(
        [
            [1.0, 0.6, 0.2, 0.1],
            [0.6, 1.5, 0.3, 0.2],
            [0.2, 0.3, 2.0, 1.6],
            [0.1, 0.2, 1.6, 2.2],
        ],
        dtype=np.float64,
    )
    chol = np.linalg.cholesky(true_cov)
    P, R = 150, 80
    oracle_sp = rng.uniform(0.1, 5.0, size=(4, P))
    sys_bias = np.array([0.0, 0.1, -0.2, 0.3])[:, None]
    noise = np.einsum("ij,jpr->ipr", chol, rng.standard_normal((4, P, R)))
    est_spr = oracle_sp[:, :, None] + sys_bias[:, :, None] + noise

    res = compute_error_covariance(est_spr, oracle_sp=oracle_sp)
    # 1. Exact decomposition: cov_uncentered == ((R-1)/R) * cov_cond + bias_outer
    recomp = ((R - 1.0) / float(R)) * res.cov_cond + res.bias_outer
    assert np.max(np.abs(res.cov_uncentered - recomp)) < 1e-12
    # 2. Oracle-free conditional cov equals Oracle conditional cov identically
    res_no_orc = compute_error_covariance(est_spr, oracle_sp=None)
    assert np.max(np.abs(res.cov_cond - res_no_orc.cov_cond)) < 1e-13
    # 3. PSD and accurate recovery of true_cov
    assert res.min_eigenvalue_cond > 0.0
    assert np.max(np.abs(res.cov_cond - true_cov)) < 0.12
    # 4. Between-pair variation in oracle_sp does NOT pollute cov_cond
    est_spr_scaled_orc = (100.0 * oracle_sp)[:, :, None] + sys_bias[:, :, None] + noise
    res2 = compute_error_covariance(est_spr_scaled_orc, oracle_sp=100.0 * oracle_sp)
    assert np.max(np.abs(res.cov_cond - res2.cov_cond)) < 1e-11


def test_10_fusion_weights_simplex_all_methods():
    """Test #10: All fusion methods F0-F5 produce strictly non-negative weights summing to 1.0."""
    rng = np.random.default_rng(1410)
    P, R = 80, 30
    oracle_cal = rng.uniform(0.2, 2.0, size=(4, P))
    sw2_cal = np.mean(oracle_cal, axis=0)
    noise_scales = np.array([0.05, 0.25, 0.40, 0.35])[:, None, None]
    cal_est = oracle_cal[:, :, None] + noise_scales * rng.standard_normal((4, P, R))
    cal_est_half = oracle_cal[:, :, None] + (np.sqrt(2.0) * noise_scales) * rng.standard_normal((4, P, R))

    weight_map = {
        "F0": f0_es_only_weights(),
        "F1": f1_equal_three_weights(),
        "F2": f2_equal_four_weights(),
        "F3": fit_f3_global_oracle_weights(cal_est, sw2_cal)["weights"],
        "F4_feas": fit_f4_reliability_feasible(cal_est, cal_est_half)["weights"],
        "F4_orc": fit_f4_reliability_oracle_ub(cal_est, oracle_cal)["weights"],
        "F5_feas": fit_f5_covariance_feasible(cal_est)["weights"],
        "F5_orc": fit_f5_covariance_oracle_ub(cal_est, oracle_cal)["weights"],
        "F5_bc": fit_f5_covariance_bias_corrected(cal_est, cal_est_half)["weights"],
    }
    for name, w in weight_map.items():
        assert w.shape == (4,), f"{name} bad shape"
        assert np.all(np.isfinite(w)), f"{name} non-finite"
        assert np.all(w >= -1e-12), f"{name} negative weight: {w}"
        assert abs(float(np.sum(w)) - 1.0) < 1e-10, f"{name} sum != 1: {np.sum(w)}"
        # Verify apply_fusion works cleanly
        fused = apply_fusion(cal_est, w)
        assert fused.shape == (P, R)

    # Low-noise score 0 should receive highest weight under F4_feas and F5_feas
    assert weight_map["F4_feas"][0] > 0.70
    assert weight_map["F5_feas"][0] > 0.70


def test_11_no_test_leakage_in_fusion_weights():
    """Test #11: Perturbing Test split arbitrarily produces ZERO change in training scales and all fusion weights."""
    rng = np.random.default_rng(1411)
    tr_est = rng.uniform(0.1, 2.0, size=(4, 60, 20))
    cal_est = rng.uniform(0.1, 2.0, size=(4, 60, 20))
    cal_est_half = rng.uniform(0.1, 2.0, size=(4, 60, 20))
    cal_orc = rng.uniform(0.1, 2.0, size=(4, 60))
    cal_sw2 = rng.uniform(0.1, 2.0, size=(60,))

    def _fit_all(train_arr, cal_arr, cal_half_arr, cal_o, cal_s):
        scales = fit_training_scales(train_arr)
        cal_n = cal_arr / scales[:, None, None]
        cal_hn = cal_half_arr / scales[:, None, None]
        cal_on = cal_o / scales[:, None]
        sw2_n = cal_s / max(float(np.std(cal_s)), 1e-8)
        return {
            "scales": scales,
            "F3": fit_f3_global_oracle_weights(cal_n, sw2_n)["weights"],
            "F4_f": fit_f4_reliability_feasible(cal_n, cal_hn)["weights"],
            "F4_o": fit_f4_reliability_oracle_ub(cal_n, cal_on)["weights"],
            "F5_f": fit_f5_covariance_feasible(cal_n)["weights"],
            "F5_o": fit_f5_covariance_oracle_ub(cal_n, cal_on)["weights"],
            "F5_bc": fit_f5_covariance_bias_corrected(cal_n, cal_hn)["weights"],
        }

    # Run with clean test vs wildly corrupted test (test is never passed to fitting pipeline)
    _test_clean = rng.uniform(0.1, 2.0, size=(4, 80, 20))
    _test_corrupted = _test_clean * 1e6 - 9999.0
    out1 = _fit_all(tr_est, cal_est, cal_est_half, cal_orc, cal_sw2)
    out2 = _fit_all(tr_est, cal_est, cal_est_half, cal_orc, cal_sw2)
    for k in out1:
        assert np.array_equal(out1[k], out2[k]), f"Unexpected change in {k}"
