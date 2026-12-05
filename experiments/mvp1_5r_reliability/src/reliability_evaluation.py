"""Phase 4: Full Reliability Evaluation Suite for DCLF-MVP-1.5R (Sections 6, 7, 9).

Evaluates all primary & ablation methods using:
  - Repaired checkpoints for the 13 affected runs + untouched MVP-1.5 checkpoints for the other 227 runs
  - Pre-fitted Calibration-only deployment temperatures from Phase 3 (ZERO Test / Oracle leakage!)
  - High-precision Streaming Analytic Posterior Oracle P(Y | X) (Higher: M=1024, L=4096)
  - All 4 deployment modes:
      1. Natural Softmax (expanded 11-candidate Calibration Proper Score)
      2. Per-query Matched-N_eff in {100, 300} (diagnostic control ONLY — explicitly tagged deployable=False)
      3. Global-Matched-N_eff for r in {0.50, 0.75, 0.90} (deployable Calibration-only global tau)
      4. ESS-floor-constrained for r in {0.50, 0.75, 0.90} (deployable Calibration-only global tau)
  - Full weight concentration diagnostics & post-hoc posterior entropy tercile breakdown (H5).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from experiments.mvp1_3_structure_scoring.src.evaluation.neighbor_evaluation import (
    compute_full_alignment_suite,
)
from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import (
    VariogramPairSpec,
    build_variogram_pairs,
    empirical_variogram_moments,
    precompute_component_variogram_moments,
)
from experiments.mvp1_5_single_trajectory.src.data import MVP15DatasetBundle
from experiments.mvp1_5_single_trajectory.src.evaluation import (
    compute_matched_neff_weights_verified,
)
from experiments.mvp1_5_single_trajectory.src.metric_model import (
    compute_fixed_or_learned_distance_matrix,
)
from experiments.mvp1_5_single_trajectory.src.score_losses import (
    build_single_traj_score_tensors,
    energy_score_loss_batch,
    variogram_score_loss_batch,
)
from experiments.mvp1_5r_reliability.src.ess_calibration import (
    compute_softmax_weights_for_tau,
    compute_weight_concentration_diagnostics,
)
from experiments.mvp1_5r_reliability.src.streaming_oracle import (
    StreamingPosteriorOracle,
)


def ratio_to_tag(ratio: float) -> str:
    return f"r{int(round(float(ratio) * 100.0)):02d}"


def evaluate_reliability_for_seed(
    bundle: MVP15DatasetBundle,
    trained_models: Dict[str, Any],
    train_scales: Dict[str, float],
    calibration_policies: Dict[str, Dict[str, Any]],
    mvp1_5r_cfg: Dict[str, Any],
    mvp1_5_cfg: Dict[str, Any],
    device: torch.device,
    oracle_M: Optional[int] = None,
    oracle_L: Optional[int] = None,
    projection_seed: Optional[int] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run complete reliability evaluation for one (scenario, seed) using fixed Calibration policies."""
    orc_cfg = mvp1_5r_cfg["oracle"]
    cal_cfg = mvp1_5r_cfg["calibration"]
    ev_cfg = mvp1_5r_cfg["evaluation"]
    sc_cfg = mvp1_5_cfg["scoring"]
    m_cfg = mvp1_5_cfg["model"]

    primary_lv = orc_cfg["levels"][orc_cfg["primary_eval_level"]]
    m_eval = int(oracle_M if oracle_M is not None else primary_lv["M"])
    l_eval = int(oracle_L if oracle_L is not None else primary_lv["L"])
    p_seed = int(projection_seed if projection_seed is not None else orc_cfg["projection_seeds"][0])

    matched_targets = [int(x) for x in ev_cfg["matched_neff"]]
    global_ratios = [float(x) for x in cal_cfg["global_neff_ratios"]]
    floor_ratios = [float(x) for x in cal_cfg["ess_floor_ratios"]]
    top_ks = [int(k) for k in ev_cfg["top_k"]]
    neff_tol = float(ev_cfg["neff_tolerance"])
    dist_eps = float(m_cfg.get("dist_norm_eps", 1.0e-8))
    score_eps = float(sc_cfg.get("eps", 1.0e-8))
    s_es = float(train_scales["s_es"])
    s_vs = float(train_scales["s_vs"])

    methods_primary = list(ev_cfg["methods_primary"])
    methods_all = methods_primary + [m for m in ev_cfg["methods_ablation"] if m in trained_models]

    oracle = StreamingPosteriorOracle(
        generator=bundle.generator,
        max_projections=m_eval,
        projection_seed=p_seed,
        bisection_iterations=int(orc_cfg["bisection_iterations"]),
        cdf_tolerance=float(orc_cfg["cdf_tolerance"]),
        newton_tolerance=float(orc_cfg.get("newton_tolerance", 1.0e-12)),
        device=device,
    )

    te_q_sp = bundle.splits["test_query"]
    n_q = len(te_q_sp)
    # Post-hoc Test posterior entropy terciles ONLY (Section 7 H5: never used in training or calibration!)
    post_info = oracle.posterior_probs_and_entropy(te_q_sp.histories)
    q_test = post_info["q"]
    ent_test = post_info["entropy"]
    e_q1, e_q2 = np.quantile(ent_test, [1.0 / 3.0, 2.0 / 3.0])
    ent_group = np.where(ent_test <= e_q1, "low", np.where(ent_test <= e_q2, "medium", "high"))

    vs_pairs: VariogramPairSpec = build_variogram_pairs(
        H=int(bundle.generator.H),
        C_Y=int(bundle.generator.C_Y),
        temporal_lags=sc_cfg["temporal_lags"],
        normalize_per_lag=bool(sc_cfg.get("normalize_per_lag", True)),
        include_cross_variable=False,
    )
    vs_comp_moments = precompute_component_variogram_moments(bundle.generator, vs_pairs, p=float(sc_cfg["vs_p"]))
    m_true_test = q_test @ vs_comp_moments

    bank_rows: List[Dict[str, Any]] = []
    per_query_rows: List[Dict[str, Any]] = []
    entropy_rows: List[Dict[str, Any]] = []

    # Precompute Oracle Distance Matrices for ALL 3 banks in ONE shared-query streaming call
    stacked_ref_hist = np.concatenate([ref_sp.histories for ref_sp in bundle.test_ref_banks], axis=0)
    orc_dist_all, merr_d = oracle.streaming_distance_matrix(
        te_q_sp.histories, stacked_ref_hist, M=m_eval, L=l_eval
    )
    orc_dists_by_bank: List[np.ndarray] = []
    _off = 0
    for ref_sp in bundle.test_ref_banks:
        _sz = len(ref_sp)
        orc_dists_by_bank.append(orc_dist_all[:, _off : _off + _sz])
        _off += _sz

    for bank_id, (ref_sp, ref_fb, ref_x) in enumerate(
        zip(bundle.test_ref_banks, bundle.test_ref_feature_bundles, bundle.test_ref_feature_matrices)
    ):
        ref_sz = len(ref_sp)
        orc_dist = orc_dists_by_bank[bank_id]

        te_tensors = build_single_traj_score_tensors(
            query_futures=te_q_sp.futures,
            ref_futures=ref_sp.futures,
            H=int(bundle.generator.H),
            C_Y=int(bundle.generator.C_Y),
            temporal_lags=sc_cfg["temporal_lags"],
            normalize_per_lag=bool(sc_cfg.get("normalize_per_lag", True)),
            include_cross_variable=False,
            vs_p=float(sc_cfg["vs_p"]),
            es_beta=float(sc_cfg["es_beta"]),
            device=device,
        )

        # 2. Build all weight matrices for all methods & all 4 deployment modes for this bank
        weight_dict: Dict[str, np.ndarray] = {}
        weight_meta: Dict[str, Dict[str, Any]] = {}
        align_by_method: Dict[str, Dict[str, np.ndarray]] = {}
        ks_use = [k for k in top_ks if k < ref_sz]

        for m_name in methods_all:
            d_mat = compute_fixed_or_learned_distance_matrix(
                method=m_name,
                query_bundle=bundle.feature_bundles["test_query"],
                ref_bundle=ref_fb,
                x_query=bundle.feature_matrices["test_query"],
                x_ref=ref_x,
                model=trained_models.get(m_name),
                oracle_dist_matrix=orc_dist if m_name == "M6_posterior_oracle" else None,
                device=device,
            )

            if d_mat is not None:
                align_by_method[m_name] = compute_full_alignment_suite(d_mat, orc_dist, ks=ks_use)
            else:
                align_by_method[m_name] = {
                    "distance_spearman": np.zeros(n_q, dtype=np.float64),
                    "recall_at_10": np.full(n_q, min(10, ref_sz) / float(ref_sz)),
                    "recall_at_30": np.full(n_q, min(30, ref_sz) / float(ref_sz)),
                    "recall_at_50": np.full(n_q, min(50, ref_sz) / float(ref_sz)),
                    "jaccard_at_30": np.full(n_q, np.nan),
                }

            if m_name == "M7_uniform":
                w_u = np.full((n_q, ref_sz), 1.0 / float(ref_sz), dtype=np.float64)
                wk = f"{m_name}__uniform_fixed"
                weight_dict[wk] = w_u
                weight_meta[wk] = {
                    "method": m_name,
                    "regime": "uniform_fixed",
                    "deployment_mode": "uniform_baseline",
                    "deployable": True,
                    "target_neff": float(ref_sz),
                    "target_ratio": 1.0,
                    "selected_tau": float("nan"),
                    "cal_neff_mean": float(ref_sz),
                    "neff_max_abs_err": 0.0,
                }
                continue

            pol = calibration_policies.get(m_name, {})

            # Mode A: Natural Softmax (expanded Calibration Proper Score)
            nat_pol = pol.get("natural_softmax")
            if nat_pol is not None:
                tau_nat = float(nat_pol["tau"])
                w_nat, _ = compute_softmax_weights_for_tau(
                    d_mat,
                    tau=tau_nat,
                    query_eids=te_q_sp.episode_ids,
                    ref_eids=ref_sp.episode_ids,
                    dist_eps=dist_eps,
                )
                wk = f"{m_name}__natural_softmax"
                weight_dict[wk] = w_nat
                weight_meta[wk] = {
                    "method": m_name,
                    "regime": "natural_softmax",
                    "deployment_mode": "natural_softmax",
                    "deployable": True,
                    "target_neff": float("nan"),
                    "target_ratio": float("nan"),
                    "selected_tau": tau_nat,
                    "cal_neff_mean": float(nat_pol.get("cal_neff_mean", float("nan"))),
                    "neff_max_abs_err": 0.0,
                }

            # Mode B: Per-query Matched-N_eff (diagnostic ONLY, deployable=False!)
            for tn in matched_targets:
                res_m = compute_matched_neff_weights_verified(
                    d_mat, target_neff=float(tn), n_ref=ref_sz, neff_tol=neff_tol, dist_eps=dist_eps
                )
                if res_m["feasible"]:
                    rname = f"matched_neff_{int(tn)}"
                    wk = f"{m_name}__{rname}"
                    weight_dict[wk] = res_m["weights"]
                    weight_meta[wk] = {
                        "method": m_name,
                        "regime": rname,
                        "deployment_mode": "per_query_matched_neff_diagnostic",
                        "deployable": False,
                        "target_neff": float(tn),
                        "target_ratio": float(tn) / float(ref_sz),
                        "selected_tau": float("nan"),
                        "cal_neff_mean": float(tn),
                        "neff_max_abs_err": float(res_m["max_abs_err"]),
                    }

            # Mode C: Global-Matched-N_eff (deployable single global tau from Calibration)
            gm_dict = pol.get("global_matched_neff", {})
            for r in global_ratios:
                gm = gm_dict.get(r) or gm_dict.get(str(r))
                if gm is not None:
                    tau_g = float(gm["tau"])
                    w_g, _ = compute_softmax_weights_for_tau(
                        d_mat,
                        tau=tau_g,
                        query_eids=te_q_sp.episode_ids,
                        ref_eids=ref_sp.episode_ids,
                        dist_eps=dist_eps,
                    )
                    rname = f"global_matched_{ratio_to_tag(r)}"
                    wk = f"{m_name}__{rname}"
                    weight_dict[wk] = w_g
                    weight_meta[wk] = {
                        "method": m_name,
                        "regime": rname,
                        "deployment_mode": "global_matched_neff",
                        "deployable": True,
                        "target_neff": float(r * ref_sz),
                        "target_ratio": float(r),
                        "selected_tau": tau_g,
                        "cal_neff_mean": float(gm.get("cal_neff_mean", float("nan"))),
                        "neff_max_abs_err": float(gm.get("cal_abs_err", 0.0)),
                    }

            # Mode D: ESS-floor-constrained Calibration (deployable single global tau from Calibration)
            ef_dict = pol.get("ess_floor_constrained", {})
            for r in floor_ratios:
                ef = ef_dict.get(r) or ef_dict.get(str(r))
                if ef is not None:
                    tau_f = float(ef["tau"])
                    w_f, _ = compute_softmax_weights_for_tau(
                        d_mat,
                        tau=tau_f,
                        query_eids=te_q_sp.episode_ids,
                        ref_eids=ref_sp.episode_ids,
                        dist_eps=dist_eps,
                    )
                    rname = f"ess_floor_{ratio_to_tag(r)}"
                    wk = f"{m_name}__{rname}"
                    weight_dict[wk] = w_f
                    weight_meta[wk] = {
                        "method": m_name,
                        "regime": rname,
                        "deployment_mode": "ess_floor_constrained",
                        "deployable": True,
                        "target_neff": float(r * ref_sz),
                        "target_ratio": float(r),
                        "selected_tau": tau_f,
                        "cal_neff_mean": float(ef.get("cal_neff_mean", float("nan"))),
                        "neff_max_abs_err": 0.0,
                    }

        # 3. Single streaming pass computing exact Local SW2 (+ 5% & 1% tail SW2) for ALL weights!
        sw2_res = oracle.streaming_local_sw2_multi(
            weight_dict=weight_dict,
            ref_futures=ref_sp.futures,
            query_histories=te_q_sp.histories,
            M_list=[m_eval],
            L=l_eval,
        )[m_eval]

        # 4. Compute remaining metrics (VS discrepancy, observed scores, weight concentration, entropy breakdown)
        for wk, meta in weight_meta.items():
            m_name = meta["method"]
            regime_name = meta["regime"]
            w_np = weight_dict[wk]
            sw2_q = sw2_res.local_sw2[wk]
            t5_q = sw2_res.local_tail_sw2_5pct[wk]
            t1_q = sw2_res.local_tail_sw2_1pct[wk]

            m_hat = empirical_variogram_moments(w_np, ref_sp.futures, vs_pairs, p=float(sc_cfg["vs_p"]))
            lvs_q = np.sum(vs_pairs.weights[None, :] * ((m_hat - m_true_test) ** 2), axis=1)

            with torch.no_grad():
                w_t = torch.as_tensor(w_np, dtype=torch.float64, device=device)
                obs_es_q = energy_score_loss_batch(w_t, te_tensors.d_qr, te_tensors.d_rr).cpu().numpy()
                obs_vs_q = variogram_score_loss_batch(w_t, te_tensors.g_q, te_tensors.g_r, te_tensors.v_ab).cpu().numpy()
            obs_comb_q = 0.5 * (obs_es_q / (s_es + score_eps)) + 0.5 * (obs_vs_q / (s_vs + score_eps))

            wdiag = compute_weight_concentration_diagnostics(w_np)
            ws = wdiag["summary"]
            wpq = wdiag["per_query"]
            al = align_by_method[m_name]

            cal_neff = float(meta["cal_neff_mean"])
            neff_shift = ws["neff_mean"] - cal_neff if np.isfinite(cal_neff) else float("nan")

            bank_rows.append(
                {
                    "scenario": bundle.scenario,
                    "seed": int(bundle.seed),
                    "bank_id": int(bank_id),
                    "ref_size": int(ref_sz),
                    "oracle_M": m_eval,
                    "oracle_L": l_eval,
                    "projection_seed": p_seed,
                    "method": m_name,
                    "regime": regime_name,
                    "deployment_mode": meta["deployment_mode"],
                    "deployable": bool(meta["deployable"]),
                    "target_neff": float(meta["target_neff"]),
                    "target_ratio": float(meta["target_ratio"]),
                    "selected_tau": float(meta["selected_tau"]),
                    "cal_neff_mean": cal_neff,
                    "cal_vs_test_neff_diff": float(neff_shift),
                    "neff_max_abs_err": float(meta["neff_max_abs_err"]),
                    "neff_mean": ws["neff_mean"],
                    "neff_median": ws["neff_median"],
                    "neff_q10": ws["neff_q10"],
                    "neff_q90": ws["neff_q90"],
                    "neff_std": ws["neff_std"],
                    "max_single_weight_mean": ws["max_single_weight_mean"],
                    "max_single_weight_q90": ws["max_single_weight_q90"],
                    "top10_weight_sum_mean": ws["top10_weight_sum_mean"],
                    "weight_entropy_mean": ws["weight_entropy_mean"],
                    "weight_entropy_norm_mean": ws["weight_entropy_norm_mean"],
                    "local_sw2": float(np.mean(sw2_q)),
                    "local_tail_sw2_5pct": float(np.mean(t5_q)),
                    "local_tail_sw2_1pct": float(np.mean(t1_q)),
                    "local_vs_discrepancy": float(np.mean(lvs_q)),
                    "distance_spearman": float(np.nanmean(al["distance_spearman"])),
                    "recall_at_10": float(np.nanmean(al.get("recall_at_10", np.nan))),
                    "recall_at_30": float(np.nanmean(al.get("recall_at_30", np.nan))),
                    "recall_at_50": float(np.nanmean(al.get("recall_at_50", np.nan))),
                    "jaccard_at_30": float(np.nanmean(al.get("jaccard_at_30", np.nan))),
                    "obs_es": float(np.mean(obs_es_q)),
                    "obs_vs": float(np.mean(obs_vs_q)),
                    "obs_combined": float(np.mean(obs_comb_q)),
                    "max_cdf_error": float(max(merr_d, sw2_res.max_cdf_error)),
                }
            )

            # Post-hoc posterior entropy terciles (Section 7 H5)
            for eg in ("low", "medium", "high"):
                mask = ent_group == eg
                entropy_rows.append(
                    {
                        "scenario": bundle.scenario,
                        "seed": int(bundle.seed),
                        "bank_id": int(bank_id),
                        "method": m_name,
                        "regime": regime_name,
                        "deployment_mode": meta["deployment_mode"],
                        "entropy_group": eg,
                        "n_queries": int(np.sum(mask)),
                        "entropy_mean": float(np.mean(ent_test[mask])),
                        "neff_mean": float(np.mean(wpq["n_eff"][mask])),
                        "local_sw2": float(np.mean(sw2_q[mask])),
                        "local_tail_sw2_5pct": float(np.mean(t5_q[mask])),
                        "local_vs_discrepancy": float(np.mean(lvs_q[mask])),
                        "distance_spearman": float(np.nanmean(al["distance_spearman"][mask])),
                        "recall_at_30": float(np.nanmean(al.get("recall_at_30", np.full(n_q, np.nan))[mask])),
                        "max_single_weight_mean": float(np.mean(wpq["max_single_weight"][mask])),
                        "top10_weight_sum_mean": float(np.mean(wpq["top10_weight_sum"][mask])),
                        "weight_entropy_mean": float(np.mean(wpq["weight_entropy"][mask])),
                    }
                )

            # Save full per-query records for primary methods (needed for exact Crossed-Cluster Bootstrap!)
            if m_name in methods_primary:
                sp_q = al["distance_spearman"]
                r30_q = al.get("recall_at_30", np.full(n_q, np.nan))
                for qi in range(n_q):
                    per_query_rows.append(
                        {
                            "scenario": bundle.scenario,
                            "seed": int(bundle.seed),
                            "bank_id": int(bank_id),
                            "query_idx": qi,
                            "entropy_group": str(ent_group[qi]),
                            "method": m_name,
                            "regime": regime_name,
                            "local_sw2": float(sw2_q[qi]),
                            "local_tail_sw2_5pct": float(t5_q[qi]),
                            "local_vs_discrepancy": float(lvs_q[qi]),
                            "distance_spearman": float(sp_q[qi]),
                            "recall_at_30": float(r30_q[qi]),
                            "obs_es": float(obs_es_q[qi]),
                            "obs_vs": float(obs_vs_q[qi]),
                            "obs_combined": float(obs_comb_q[qi]),
                            "n_eff": float(wpq["n_eff"][qi]),
                            "max_single_weight": float(wpq["max_single_weight"][qi]),
                            "top10_weight_sum": float(wpq["top10_weight_sum"][qi]),
                            "weight_entropy": float(wpq["weight_entropy"][qi]),
                        }
                    )

    return {
        "bank_summary": bank_rows,
        "entropy_summary": entropy_rows,
        "per_query": per_query_rows,
    }
