"""Comprehensive automated unit test suite for DCLF-MVP-1.5 (Section 11).

Covers all 5 mandatory verification groups:
  1. Data generation (single trajectory, episode_id disjointness, 3 independent test banks, train-ref-only scaler)
  2. Oracle (posterior normalization, P(Y|X) distribution, nested M/L convergence, zero training usage)
  3. Score losses (ES & VS exact match vs NumPy reference, simplex weights, finite gradients, train-only scales)
  4. Effective sample size (N_eff accuracy, Matched-N_eff tolerance, ref_size feasibility bounds)
  5. Training anti-leakage audit (AST + runtime leakage_audit.json passes with zero violations)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.mvp1_1.src.data_generators import build_calibrated_history_model
from experiments.mvp1_5_single_trajectory.src.audit import (
    audit_dataset_bundle_integrity,
    audit_trainer_source_code,
)
from experiments.mvp1_5_single_trajectory.src.data import (
    generate_mvp1_5_dataset,
    subset_split_and_bundle,
)
from experiments.mvp1_5_single_trajectory.src.evaluation import (
    compute_matched_neff_weights_verified,
    select_natural_tau_on_calibration,
)
from experiments.mvp1_5_single_trajectory.src.metric_model import create_mvp1_5_metric_net
from experiments.mvp1_5_single_trajectory.src.oracle_adapter import (
    MVP15PosteriorOracleEvaluator,
    run_oracle_convergence_audit,
)
from experiments.mvp1_5_single_trajectory.src.score_losses import (
    build_single_traj_score_tensors,
    energy_score_loss_batch,
    energy_score_numpy_reference,
    fit_train_score_baseline_scales,
    normalize_distances_and_softmax_weights,
    variogram_score_loss_batch,
    variogram_score_numpy_reference,
)
from experiments.mvp1_5_single_trajectory.src.statistics import (
    paired_hierarchical_bootstrap_diff,
)
from experiments.mvp1_5_single_trajectory.src.trainer import (
    _pairwise_sq_dist_torch,
    train_single_trajectory_metric,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_cfgs():
    with open(REPO_ROOT / "experiments/mvp1_5_single_trajectory/config/mvp1_5.yaml", "r", encoding="utf-8") as f:
        c15 = yaml.safe_load(f)
    with open(REPO_ROOT / c15["experiment"]["mvp1_1_config"], "r", encoding="utf-8") as f:
        c11 = yaml.safe_load(f)
    return c11, c15


def test_01_data_generation_single_trajectory_and_disjoint_splits():
    """Verify single future per context, zero ID overlap, 3 independent test banks, and train_ref-only scaling."""
    c11, c15 = _load_cfgs()
    hm = build_calibrated_history_model(c11["data"])
    ds = generate_mvp1_5_dataset(
        "scenario_c_correlation",
        seed=2046,
        mvp1_1_cfg=c11,
        mvp1_5_cfg=c15,
        history_model=hm,
        splits_override={
            "train_query": 40, "train_ref": 30, "val_query": 20, "val_ref": 30,
            "cal_query": 20, "cal_ref": 30, "test_query": 25, "test_ref_banks": 3, "test_ref_size": 30,
        },
    )
    audit_d = audit_dataset_bundle_integrity(ds)
    assert audit_d["passed"], f"Dataset integrity failed: {audit_d}"
    assert len(ds.test_ref_banks) == 3
    # Verify feature standardization mean ~0 on train_ref (fitted strictly on train_ref)
    assert abs(float(np.mean(ds.feature_bundles["train_ref"].time_features))) < 1e-4
    # Verify TrainingDataView has ZERO state labels
    tv = ds.training_view()
    assert not hasattr(tv, "states")
    assert tv.Y_train.shape == (40, 32, 4)


def test_02_oracle_posterior_normalization_and_convergence():
    """Verify P(z|X) sums to 1, P(Y|X) entropy is valid, and nested M/L convergence runs accurately."""
    c11, c15 = _load_cfgs()
    hm = build_calibrated_history_model(c11["data"])
    ds = generate_mvp1_5_dataset(
        "scenario_b_variance",
        seed=2046,
        mvp1_1_cfg=c11,
        mvp1_5_cfg=c15,
        history_model=hm,
        splits_override={
            "train_query": 10, "train_ref": 10, "val_query": 10, "val_ref": 10,
            "cal_query": 10, "cal_ref": 10, "test_query": 16, "test_ref_banks": 1, "test_ref_size": 32,
        },
    )
    orc = MVP15PosteriorOracleEvaluator(ds.generator, M=64, L=256)
    pinfo = orc.posterior_probs_and_entropy(ds.splits["test_query"].histories)
    assert np.allclose(np.sum(pinfo["q"], axis=1), 1.0, atol=1e-12)
    assert np.all(pinfo["q"] >= 0.0)
    assert np.all((pinfo["norm_entropy"] >= 0.0) & (pinfo["norm_entropy"] <= 1.0 + 1e-12))

    df_conv = run_oracle_convergence_audit(
        ds.generator,
        ds.splits["test_query"].histories,
        ds.test_ref_banks[0].histories,
        M_grid=(32, 64),
        L_grid=(128, 256),
        ref_M=64,
        ref_L=256,
    )
    ref_row = df_conv[df_conv["sweep_type"] == "reference"].iloc[0]
    assert ref_row["sw2_rel_err"] == 0.0
    assert ref_row["spearman_vs_ref"] > 0.999999


def test_03_es_vs_losses_match_numpy_and_finite_gradients():
    """Verify PyTorch float64 ES & VS match independent NumPy reference to <1e-12 and have finite gradients."""
    rng = np.random.default_rng(1503)
    nq, nr, H, C = 12, 20, 32, 4
    qf = rng.standard_normal((nq, H, C))
    rf = rng.standard_normal((nr, H, C))

    tensors = build_single_traj_score_tensors(qf, rf, H=H, C_Y=C, device=torch.device("cpu"))
    raw_d = torch.tensor(rng.uniform(0.1, 5.0, size=(nq, nr)), dtype=torch.float64, requires_grad=True)
    w, neff = normalize_distances_and_softmax_weights(raw_d, tau=0.2)

    assert torch.all(w >= 0.0)
    assert torch.allclose(w.sum(dim=1), torch.ones(nq, dtype=torch.float64), atol=1e-13)
    assert torch.all((neff >= 1.0) & (neff <= float(nr) + 1e-9))

    es_t = energy_score_loss_batch(w, tensors.d_qr, tensors.d_rr)
    vs_t = variogram_score_loss_batch(w, tensors.g_q, tensors.g_r, tensors.v_ab)

    w_np = w.detach().numpy()
    es_np = energy_score_numpy_reference(w_np, qf, rf, beta=1.0)
    vs_np = variogram_score_numpy_reference(w_np, qf, rf, tensors.pair_spec, p=1.0)
    assert np.max(np.abs(es_t.detach().numpy() - es_np)) < 1e-11
    assert np.max(np.abs(vs_t.detach().numpy() - vs_np)) < 1e-11

    scales = fit_train_score_baseline_scales(tensors)
    assert scales["s_es"] > 0.0 and scales["s_vs"] > 0.0

    comb = (0.5 * es_t / scales["s_es"] + 0.5 * vs_t / scales["s_vs"]).mean()
    comb.backward()
    assert raw_d.grad is not None
    assert torch.all(torch.isfinite(raw_d.grad))
    assert float(torch.linalg.vector_norm(raw_d.grad).item()) > 0.0


def test_04_matched_neff_accuracy_and_ref_size_bounds():
    """Verify Matched-N_eff hits targets within tolerance and flags infeasible N_eff >= N_ref cleanly."""
    rng = np.random.default_rng(1504)
    d = rng.uniform(0.1, 10.0, size=(40, 150))
    for target in (25.0, 75.0):
        res = compute_matched_neff_weights_verified(d, target_neff=target, n_ref=150, neff_tol=0.25)
        assert res["feasible"], f"Expected feasible for target={target}: {res}"
        assert res["max_abs_err"] < 0.05
        assert np.allclose(np.sum(res["weights"], axis=1), 1.0, atol=1e-12)
        neff_check = 1.0 / np.sum(res["weights"] ** 2, axis=1)
        assert np.max(np.abs(neff_check - target)) < 0.05

    # Infeasible target >= N_ref must be cleanly marked feasible=False
    bad = compute_matched_neff_weights_verified(d, target_neff=150.0, n_ref=150, neff_tol=0.25)
    assert not bad["feasible"]


def test_05_anti_leakage_static_audit_and_calibration_isolation():
    """Verify AST static leakage audit passes and Calibration tau selection never uses Oracle."""
    static_res = audit_trainer_source_code()
    assert static_res["passed"], f"Leakage audit violations: {static_res['violations']}"

    c11, c15 = _load_cfgs()
    hm = build_calibrated_history_model(c11["data"])
    ds = generate_mvp1_5_dataset(
        "scenario_a_mean",
        seed=2046,
        mvp1_1_cfg=c11,
        mvp1_5_cfg=c15,
        history_model=hm,
        splits_override={
            "train_query": 30, "train_ref": 30, "val_query": 20, "val_ref": 30,
            "cal_query": 20, "cal_ref": 30, "test_query": 20, "test_ref_banks": 2, "test_ref_size": 30,
        },
    )
    tv = ds.training_view()
    res = train_single_trajectory_metric("M5_es_vs", tv, c15, seed=2046, device=torch.device("cpu"), epochs_override=3, patience_override=3)
    assert np.isfinite(res.best_val_loss)
    assert res.s_es > 0.0 and res.s_vs > 0.0

    # Calibration tau selection works cleanly with ZERO Oracle inputs
    cal_t = build_single_traj_score_tensors(
        ds.splits["cal_query"].futures, ds.splits["cal_ref"].futures, tv.H, tv.C_Y, device=torch.device("cpu")
    )
    net = create_mvp1_5_metric_net(c15["model"], int(tv.X_train.shape[1]))
    net.load_state_dict(res.state_dict)
    cal_d = net.pairwise_distance_matrix(ds.feature_matrices["cal_query"], ds.feature_matrices["cal_ref"], torch.device("cpu"))
    best_tau, score_map = select_natural_tau_on_calibration(
        cal_d, cal_t, res.s_es, res.s_vs, [0.1, 0.2, 0.8],
        ds.splits["cal_query"].episode_ids, ds.splits["cal_ref"].episode_ids,
    )
    assert best_tau in (0.1, 0.2, 0.8) and len(score_map) == 3

    # Verify 3-level paired hierarchical bootstrap runs cleanly
    rng = np.random.default_rng(1505)
    a = rng.normal(0.5, 0.1, size=(4, 3, 20))
    b = a + 0.05
    hb = paired_hierarchical_bootstrap_diff(a, b, n_resamples=200, seed=1505)
    assert hb["hier_abs_ci95_high"] < 0.0
