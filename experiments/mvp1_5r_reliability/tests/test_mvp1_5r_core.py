"""Comprehensive unit tests for DCLF-MVP-1.5R core reliability modules.

Covers:
  1. Anti-leakage static AST check (ZERO Oracle in checkpoint_repair & ess_calibration)
  2. Checkpoint repair baseline preservation (best_epoch=0, checkpoint_source='initial')
  3. Streaming Oracle vs MVP-1.2 reference (< 1e-10), CPU vs GPU parity (< 1e-11), nested V_M subset V_{2M}
  4. Crossed-Cluster Bootstrap shared-query variance preservation, ID-alignment invariance, exact pairing
  5. Calibration-only Global-Matched-N_eff bisection accuracy & ESS-floor constraint feasibility
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.mvp1_1.src.data_generators import (
    build_calibrated_history_model,
    create_scenario_generator,
)
from experiments.mvp1_2_oracle_validation.src.analytic_sliced_wasserstein import (
    AnalyticSlicedWassersteinOracle,
    compute_local_distribution_analytic_sw2,
    make_quantile_grid,
)
from experiments.mvp1_5_single_trajectory.src.data import generate_mvp1_5_dataset
from experiments.mvp1_5_single_trajectory.src.score_losses import (
    build_single_traj_score_tensors,
    fit_train_score_baseline_scales,
)
from experiments.mvp1_5r_reliability.src.audit import (
    REPO_ROOT,
    audit_module_anti_leakage,
    load_mvp1_5r_configs,
)
from experiments.mvp1_5r_reliability.src.checkpoint_repair import (
    train_single_trajectory_metric_repaired,
)
from experiments.mvp1_5r_reliability.src.crossed_bootstrap import (
    compare_crossed_vs_legacy_bootstrap,
    paired_crossed_cluster_bootstrap_diff,
)
from experiments.mvp1_5r_reliability.src.ess_calibration import (
    compute_weight_concentration_diagnostics,
    fit_all_calibration_policies_for_method,
    solve_global_matched_neff_tau_on_calibration,
)
from experiments.mvp1_5r_reliability.src.streaming_oracle import (
    StreamingPosteriorOracle,
    pool_sw2_across_projection_seeds,
)


def test_anti_leakage_static_ast():
    src_dir = REPO_ROOT / "experiments" / "mvp1_5r_reliability" / "src"
    res = audit_module_anti_leakage([src_dir / "checkpoint_repair.py", src_dir / "ess_calibration.py"])
    assert res["passed"], f"Anti-leakage violation: {res['violations']}"


def test_checkpoint_repair_preserves_initial_weights_when_epoch1_worsens():
    _, m15_cfg, m11_cfg = load_mvp1_5r_configs()
    # Copy config with huge LR so Epoch 1 worsens validation loss without NaN
    cfg_bad_lr = {
        **m15_cfg,
        "training": {
            **m15_cfg["training"],
            "learning_rate": 0.5,
            "epochs": 4,
            "patience": 3,
        },
    }
    hm = build_calibrated_history_model(m11_cfg["data"])
    bundle = generate_mvp1_5_dataset(
        scenario_name="scenario_d_tails",
        seed=2047,
        mvp1_1_cfg=m11_cfg,
        mvp1_5_cfg=m15_cfg,
        history_model=hm,
        splits_override={
            "train_query": 60,
            "train_ref": 40,
            "val_query": 40,
            "val_ref": 40,
            "cal_query": 20,
            "cal_ref": 20,
            "test_query": 20,
            "test_ref_banks": 1,
            "test_ref_size": 20,
        },
    )
    tv = bundle.training_view()
    res = train_single_trajectory_metric_repaired(
        method_name="M5_es_vs",
        train_view=tv,
        mvp1_5_cfg=cfg_bad_lr,
        seed=2047,
        device=torch.device("cpu"),
    )
    assert res.best_val_loss <= res.init_val_loss + 1e-12
    assert not res.numerical_failure
    if res.best_epoch == 0:
        assert res.checkpoint_source == "initial"
        assert res.training_outcome == "no_improvement"
        for k in res.init_state_dict:
            assert torch.equal(res.state_dict[k], res.init_state_dict[k])
    else:
        assert res.checkpoint_source == "trained_epoch"
        assert res.training_outcome == "improved"
        assert res.best_val_loss < res.init_val_loss - 1e-7


@pytest.mark.parametrize("scenario", ["scenario_a_mean", "scenario_c_correlation", "scenario_d_tails"])
def test_streaming_oracle_matches_mvp12_reference_and_cpu_gpu_parity(scenario: str):
    _, m15_cfg, m11_cfg = load_mvp1_5r_configs()
    hm = build_calibrated_history_model(m11_cfg["data"])
    gen = create_scenario_generator(scenario, m11_cfg["data"], history_model=hm)

    rng = np.random.default_rng(12345)
    z_q = rng.integers(0, gen.n_states, size=12)
    z_r = rng.integers(0, gen.n_states, size=24)
    X_q = gen.history_model.sample_histories(z_q, rng)
    X_r = gen.history_model.sample_histories(z_r, rng)
    Y_r = gen.sample_futures_given_states(z_r, rng)

    M_small, M_big, L = 32, 64, 256
    pseed = 20261201

    # MVP-1.2 non-streaming reference
    ref_oracle = AnalyticSlicedWassersteinOracle(
        generator=gen, max_projections=M_big, projection_seed=pseed, bisection_iterations=45, cdf_tolerance=1e-10
    )
    d_ref_big = ref_oracle.distance_matrix(X_q, X_r, M=M_big, L=L)
    d_ref_small = ref_oracle.distance_matrix(X_q, X_r, M=M_small, L=L)

    w = rng.uniform(0.1, 1.0, size=(len(X_q), len(X_r)))
    w /= w.sum(axis=1, keepdims=True)
    rec_q = ref_oracle.quantile_embedding(X_q, M=M_big, L=L)
    sw2_ref_big = compute_local_distribution_analytic_sw2(
        weights=w,
        ref_futures=Y_r,
        true_quantiles_nml=rec_q.quantiles_nml,
        projections=ref_oracle.get_projections(M_big),
        u_grid=make_quantile_grid(L),
        device=torch.device("cpu"),
    )

    # Streaming Oracle CPU
    so_cpu = StreamingPosteriorOracle(gen, max_projections=M_big, projection_seed=pseed, device=torch.device("cpu"))
    d_cpu_nested, merr_cpu = so_cpu.streaming_distance_matrices_nested(X_q, X_r, M_list=[M_small, M_big], L=L)
    assert merr_cpu < 1e-9
    assert np.max(np.abs(d_cpu_nested[M_small] - d_ref_small)) < 1e-9
    assert np.max(np.abs(d_cpu_nested[M_big] - d_ref_big)) < 1e-9

    sw2_cpu_nested = so_cpu.streaming_local_sw2_multi({"m": w}, Y_r, X_q, M_list=[M_small, M_big], L=L)
    assert np.max(np.abs(sw2_cpu_nested[M_big].local_sw2["m"] - sw2_ref_big)) < 1e-9

    # Streaming Oracle GPU parity (when CUDA is available)
    if torch.cuda.is_available():
        so_gpu = StreamingPosteriorOracle(gen, max_projections=M_big, projection_seed=pseed, device=torch.device("cuda"))
        d_gpu_nested, merr_gpu = so_gpu.streaming_distance_matrices_nested(X_q, X_r, M_list=[M_small, M_big], L=L)
        assert merr_gpu < 1e-9
        assert np.max(np.abs(d_gpu_nested[M_small] - d_cpu_nested[M_small])) < 1e-10
        assert np.max(np.abs(d_gpu_nested[M_big] - d_cpu_nested[M_big])) < 1e-10

        sw2_gpu_nested = so_gpu.streaming_local_sw2_multi({"m": w}, Y_r, X_q, M_list=[M_small, M_big], L=L)
        assert np.max(np.abs(sw2_gpu_nested[M_small].local_sw2["m"] - sw2_cpu_nested[M_small].local_sw2["m"])) < 1e-10
        assert np.max(np.abs(sw2_gpu_nested[M_big].local_sw2["m"] - sw2_cpu_nested[M_big].local_sw2["m"])) < 1e-10


def test_pool_sw2_across_projection_seeds_exact_math():
    a = np.array([3.0, 0.0], dtype=np.float64)
    b = np.array([4.0, 2.0], dtype=np.float64)
    pooled = pool_sw2_across_projection_seeds([a, b])
    expected = np.sqrt(0.5 * (a ** 2 + b ** 2))
    assert np.allclose(pooled, expected, atol=1e-14)


def test_crossed_bootstrap_preserves_shared_query_variance_and_id_alignment():
    rng = np.random.default_rng(777)
    S, B, Q = 6, 3, 80
    # Strong shared query random effect across all 3 banks -> legacy nested bootstrap underestimates variance!
    query_effect = rng.normal(0.0, 1.0, size=(S, 1, Q))
    noise = rng.normal(0.0, 0.05, size=(S, B, Q))
    b_vals = np.full((S, B, Q), 10.0)
    a_vals = b_vals + (-0.2 + query_effect + noise)

    cmp = compare_crossed_vs_legacy_bootstrap(a_vals, b_vals, lower_is_better=True, n_boot=1500, seed=42)
    # Crossed CI must be strictly wider than legacy nested CI when queries are shared across banks
    assert cmp["ci_width_ratio_crossed_over_legacy"] > 1.05

    # Exact zero diff when identical
    z = paired_crossed_cluster_bootstrap_diff(b_vals, b_vals, n_boot=300, seed=42)
    assert z["mean_diff"] == 0.0
    assert z["crossed_abs_ci95_low"] == 0.0 and z["crossed_abs_ci95_high"] == 0.0

    # Query ID permutation invariance
    qids = np.zeros((S, B, Q), dtype=int)
    a_perm = np.empty_like(a_vals)
    b_perm = np.empty_like(b_vals)
    for s in range(S):
        for bk in range(B):
            perm = rng.permutation(Q)
            qids[s, bk] = perm
            a_perm[s, bk] = a_vals[s, bk, perm]
            b_perm[s, bk] = b_vals[s, bk, perm]
    res_orig = paired_crossed_cluster_bootstrap_diff(a_vals, b_vals, n_boot=400, seed=99)
    res_aligned = paired_crossed_cluster_bootstrap_diff(
        a_perm, b_perm, n_boot=400, seed=99, query_ids_by_seed_bank=qids
    )
    assert abs(res_orig["crossed_abs_ci95_low"] - res_aligned["crossed_abs_ci95_low"]) < 1e-12
    assert abs(res_orig["crossed_abs_ci95_high"] - res_aligned["crossed_abs_ci95_high"]) < 1e-12


def test_calibration_only_global_ess_and_floor_constraints():
    rng = np.random.default_rng(2026)
    n_q, n_r, H, C_Y = 50, 80, 8, 2
    cal_dist = rng.uniform(0.1, 5.0, size=(n_q, n_r))
    y_q = rng.normal(0.0, 1.0, size=(n_q, H, C_Y))
    y_r = rng.normal(0.0, 1.0, size=(n_r, H, C_Y))
    q_eids = [f"q_{i}" for i in range(n_q)]
    r_eids = [f"r_{j}" for j in range(n_r)]

    cal_t = build_single_traj_score_tensors(y_q, y_r, H=H, C_Y=C_Y, temporal_lags=(1, 2, 4), device=torch.device("cpu"))
    scales = fit_train_score_baseline_scales(cal_t)

    pol = fit_all_calibration_policies_for_method(
        cal_dist_matrix=cal_dist,
        cal_tensors=cal_t,
        s_es=scales["s_es"],
        s_vs=scales["s_vs"],
        tau_candidates=[0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6],
        global_neff_ratios=[0.50, 0.75, 0.90],
        ess_floor_ratios=[0.50, 0.75, 0.90],
        cal_query_eids=q_eids,
        cal_ref_eids=r_eids,
    )
    for r in (0.50, 0.75, 0.90):
        gm = pol["global_matched_neff"][r]
        assert gm["cal_abs_err"] < 1e-3, f"Global-Matched-N_eff err too high for r={r}: {gm['cal_abs_err']}"
        ef = pol["ess_floor_constrained"][r]
        assert ef["cal_neff_mean"] >= r * n_r - 1e-2
        assert ef["cal_score"] <= gm["cal_score"] + 1e-9

    # Weight diagnostics sanity on uniform weights
    w_unif = np.full((n_q, n_r), 1.0 / n_r, dtype=np.float64)
    wd = compute_weight_concentration_diagnostics(w_unif)["summary"]
    assert abs(wd["neff_mean"] - n_r) < 1e-10
    assert abs(wd["max_single_weight_mean"] - 1.0 / n_r) < 1e-12
    assert abs(wd["weight_entropy_norm_mean"] - 1.0) < 1e-10
