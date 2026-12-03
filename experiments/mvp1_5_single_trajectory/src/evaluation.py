"""Comprehensive evaluation suite for MVP-1.5 (Sections 7, 8, 9).

Evaluates all 8 primary methods (M0-M7) + ablations across:
  - 3 independent Test Reference Banks (bank_id in {0, 1, 2})
  - Primary Matched-N_eff in {100, 300} on ref_size = 600 (reusing MVP-1.2 compute_matched_neff_weights)
  - Reference Size sensitivity: ref_size in {150, 300, 600} with matched ratios {1/6, 1/2}
  - Natural Softmax weights with tau selected STRICTLY on Calibration single-trajectory combined ES+VS score
  - Four metric classes:
      1. Primary: Local SW2 vs Analytic Posterior Oracle P(Y | X)
      2. Structural: Local Variogram Discrepancy, Distance Spearman, Recall@{10,30,50}, Jaccard@30
      3. Observed single-trajectory proper scores: Obs ES, Obs VS, Obs Combined
      4. Posterior entropy tercile stratification (low / medium / high entropy of q(z|X))
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from experiments.mvp1_1.src.metric_methods import compute_full_softmax_weights
from experiments.mvp1_2_oracle_validation.src.metric_re_evaluation import (
    compute_matched_neff_weights,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.neighbor_evaluation import (
    compute_full_alignment_suite,
)
from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import (
    VariogramPairSpec,
    build_variogram_pairs,
    empirical_variogram_moments,
    precompute_component_variogram_moments,
)
from experiments.mvp1_5_single_trajectory.src.data import (
    MVP15DatasetBundle,
    subset_split_and_bundle,
)
from experiments.mvp1_5_single_trajectory.src.metric_model import (
    compute_fixed_or_learned_distance_matrix,
    normalize_distance_rows_median,
)
from experiments.mvp1_5_single_trajectory.src.oracle_adapter import (
    MVP15PosteriorOracleEvaluator,
)
from experiments.mvp1_5_single_trajectory.src.score_losses import (
    build_single_traj_score_tensors,
    energy_score_loss_batch,
    variogram_score_loss_batch,
)


def select_natural_tau_on_calibration(
    cal_dist_matrix: Optional[np.ndarray],
    cal_tensors,
    s_es: float,
    s_vs: float,
    tau_candidates: Sequence[float],
    cal_query_eids: Sequence[str],
    cal_ref_eids: Sequence[str],
    dist_eps: float = 1.0e-8,
    score_eps: float = 1.0e-8,
) -> Tuple[float, Dict[float, float]]:
    """Select deployment temperature tau STRICTLY on Calibration single-trajectory combined ES+VS score.

    ZERO Oracle information and ZERO Test data enter this function.
    """
    if cal_dist_matrix is None:
        return float("nan"), {}
    d_norm = normalize_distance_rows_median(cal_dist_matrix, eps=dist_eps)
    dev = cal_tensors.d_qr.device
    scores_by_tau: Dict[float, float] = {}
    best_tau = float(tau_candidates[0])
    best_score = float("inf")

    with torch.no_grad():
        for tau in tau_candidates:
            w_np, _ = compute_full_softmax_weights(
                d_norm, tau=float(tau), query_episode_ids=cal_query_eids, ref_episode_ids=cal_ref_eids
            )
            w_t = torch.as_tensor(w_np, dtype=torch.float64, device=dev)
            es = energy_score_loss_batch(w_t, cal_tensors.d_qr, cal_tensors.d_rr)
            vs = variogram_score_loss_batch(w_t, cal_tensors.g_q, cal_tensors.g_r, cal_tensors.v_ab)
            comb = 0.5 * (es / (s_es + score_eps)) + 0.5 * (vs / (s_vs + score_eps))
            val = float(comb.mean().item())
            scores_by_tau[float(tau)] = val
            if val < best_score:
                best_score = val
                best_tau = float(tau)
    return best_tau, scores_by_tau


def compute_matched_neff_weights_verified(
    dist_matrix: Optional[np.ndarray],
    target_neff: float,
    n_ref: int,
    neff_tol: float = 0.5,
    dist_eps: float = 1.0e-8,
) -> Dict[str, Any]:
    """Reuse MVP-1.2 compute_matched_neff_weights on median-normalized distances + verify tolerance."""
    if dist_matrix is None:
        # M7_uniform: fixed 1/N_ref weights (not distance-driven)
        return {
            "feasible": False,
            "weights": None,
            "neff": None,
            "max_abs_err": float("nan"),
            "mean_abs_err": float("nan"),
        }
    n_q = dist_matrix.shape[0]
    if target_neff <= 1.0 or target_neff >= float(n_ref) - 0.5:
        return {
            "feasible": False,
            "weights": None,
            "neff": None,
            "max_abs_err": float("nan"),
            "mean_abs_err": float("nan"),
        }
    d_norm = normalize_distance_rows_median(dist_matrix, eps=dist_eps)
    w, neff = compute_matched_neff_weights(d_norm, target_neff=float(target_neff), n_bisect=40)
    abs_err = np.abs(neff - float(target_neff))
    max_err = float(np.max(abs_err))
    mean_err = float(np.mean(abs_err))

    # If a degenerate distance matrix caused hi=50.0 to saturate, verify explicitly
    if max_err > neff_tol:
        # Fallback adaptive bracket expansion strictly checking feasibility
        d_shift = d_norm - np.min(d_norm, axis=1, keepdims=True)
        lo = np.full(n_q, 1e-6, dtype=np.float64)
        hi = np.full(n_q, 50.0, dtype=np.float64)
        for _ in range(25):
            logits = -d_shift / hi[:, None]
            logits -= np.max(logits, axis=1, keepdims=True)
            wt = np.exp(logits)
            wt /= np.sum(wt, axis=1, keepdims=True)
            nf = 1.0 / np.maximum(np.sum(wt * wt, axis=1), 1e-15)
            need = (nf < target_neff) & (hi < 1e9)
            if not np.any(need):
                break
            hi = np.where(need, hi * 4.0, hi)
        for _ in range(50):
            mid = np.sqrt(lo * hi)
            logits = -d_shift / mid[:, None]
            logits -= np.max(logits, axis=1, keepdims=True)
            wt = np.exp(logits)
            wt /= np.sum(wt, axis=1, keepdims=True)
            nf = 1.0 / np.maximum(np.sum(wt * wt, axis=1), 1e-15)
            lo = np.where(nf < target_neff, mid, lo)
            hi = np.where(nf < target_neff, hi, mid)
        tau_f = np.sqrt(lo * hi)
        logits = -d_shift / tau_f[:, None]
        logits -= np.max(logits, axis=1, keepdims=True)
        w = np.exp(logits)
        w /= np.sum(w, axis=1, keepdims=True)
        neff = 1.0 / np.maximum(np.sum(w * w, axis=1), 1e-15)
        abs_err = np.abs(neff - float(target_neff))
        max_err = float(np.max(abs_err))
        mean_err = float(np.mean(abs_err))

    return {
        "feasible": bool(max_err <= neff_tol),
        "weights": w,
        "neff": neff,
        "max_abs_err": max_err,
        "mean_abs_err": mean_err,
    }


def evaluate_all_methods_for_seed(
    bundle: MVP15DatasetBundle,
    trained_models: Dict[str, Any],
    train_scales: Dict[str, float],
    cfg: Dict[str, Any],
    device: torch.device,
    oracle_M_override: Optional[int] = None,
    oracle_L_override: Optional[int] = None,
    ref_sizes_override: Optional[Sequence[int]] = None,
    matched_neff_override: Optional[Sequence[int]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Evaluate all primary + ablation methods across all Test Reference Banks, ref sizes, and N_eff regimes."""
    orc_cfg = cfg["oracle"]
    sc_cfg = cfg["scoring"]
    ev_cfg = cfg["evaluation"]
    m_cfg = cfg["model"]

    M_eval = int(oracle_M_override if oracle_M_override is not None else orc_cfg["projections"])
    L_eval = int(oracle_L_override if oracle_L_override is not None else orc_cfg["quantiles"])
    ref_sizes = [int(x) for x in (ref_sizes_override if ref_sizes_override is not None else ev_cfg["reference_sizes"])]
    full_ref_size = max(ref_sizes)
    ratios = [float(x) for x in ev_cfg["matched_neff_ratios"]]
    neff_tol = float(ev_cfg["neff_tolerance"])
    tau_candidates = [float(x) for x in ev_cfg["tau_candidates"]]
    top_ks = [int(k) for k in ev_cfg["top_k"]]
    dist_eps = float(m_cfg.get("dist_norm_eps", 1.0e-8))
    score_eps = float(sc_cfg.get("eps", 1.0e-8))
    s_es = float(train_scales["s_es"])
    s_vs = float(train_scales["s_vs"])

    # Evaluation-only Analytic Posterior Oracle P(Y | X)
    oracle = MVP15PosteriorOracleEvaluator(
        generator=bundle.generator,
        M=M_eval,
        L=L_eval,
        projection_seed=int(orc_cfg["projection_seed"]),
        bisection_iterations=int(orc_cfg["bisection_iterations"]),
        cdf_tolerance=float(orc_cfg["cdf_tolerance"]),
        chunk_size=int(orc_cfg.get("chunk_size", 128)),
    )
    te_q_sp = bundle.splits["test_query"]
    post_info = oracle.posterior_probs_and_entropy(te_q_sp.histories)
    q_test = post_info["q"]
    ent_test = post_info["entropy"]
    # Posterior entropy terciles (low / medium / high)
    e_q1, e_q2 = np.quantile(ent_test, [1.0 / 3.0, 2.0 / 3.0])
    ent_group = np.where(ent_test <= e_q1, "low", np.where(ent_test <= e_q2, "medium", "high"))

    rec_test_q = oracle.precompute_query_embedding(te_q_sp.histories, cache_key="test_query")

    vs_pairs: VariogramPairSpec = build_variogram_pairs(
        H=int(bundle.generator.H),
        C_Y=int(bundle.generator.C_Y),
        temporal_lags=sc_cfg["temporal_lags"],
        normalize_per_lag=bool(sc_cfg.get("normalize_per_lag", True)),
        include_cross_variable=False,
    )
    vs_comp_moments = precompute_component_variogram_moments(bundle.generator, vs_pairs, p=float(sc_cfg["vs_p"]))
    m_true_test = q_test @ vs_comp_moments  # (N_test, N_vs_pairs)

    # Precompute Calibration single-trajectory tensors (strictly Oracle-free for tau selection)
    cal_q_sp = bundle.splits["cal_query"]
    cal_r_sp = bundle.splits["cal_ref"]
    cal_tensors = build_single_traj_score_tensors(
        query_futures=cal_q_sp.futures,
        ref_futures=cal_r_sp.futures,
        H=int(bundle.generator.H),
        C_Y=int(bundle.generator.C_Y),
        temporal_lags=sc_cfg["temporal_lags"],
        normalize_per_lag=bool(sc_cfg.get("normalize_per_lag", True)),
        include_cross_variable=False,
        vs_p=float(sc_cfg["vs_p"]),
        es_beta=float(sc_cfg["es_beta"]),
        device=device,
    )
    # Oracle calibration distance ONLY for M6_posterior_oracle (theoretical upper bound)
    cal_oracle_dist = oracle.oracle_distance_matrix(
        cal_q_sp.histories, cal_r_sp.histories, key_q="cal_query", key_r="cal_ref"
    )

    methods_all = list(cfg["methods"]["primary"]) + [m for m in cfg["methods"]["ablation"] if m in trained_models]

    # Select natural deployment tau per method strictly on Calibration split
    selected_tau_by_method: Dict[str, float] = {}
    for m_name in methods_all:
        cal_d = compute_fixed_or_learned_distance_matrix(
            method=m_name,
            query_bundle=bundle.feature_bundles["cal_query"],
            ref_bundle=bundle.feature_bundles["cal_ref"],
            x_query=bundle.feature_matrices["cal_query"],
            x_ref=bundle.feature_matrices["cal_ref"],
            model=trained_models.get(m_name),
            oracle_dist_matrix=cal_oracle_dist if m_name == "M6_posterior_oracle" else None,
            device=device,
        )
        best_tau, _ = select_natural_tau_on_calibration(
            cal_dist_matrix=cal_d,
            cal_tensors=cal_tensors,
            s_es=s_es,
            s_vs=s_vs,
            tau_candidates=tau_candidates,
            cal_query_eids=cal_q_sp.episode_ids,
            cal_ref_eids=cal_r_sp.episode_ids,
            dist_eps=dist_eps,
            score_eps=score_eps,
        )
        selected_tau_by_method[m_name] = best_tau

    bank_summary_rows: List[Dict[str, Any]] = []
    per_query_rows: List[Dict[str, Any]] = []
    entropy_rows: List[Dict[str, Any]] = []

    for bank_id, (ref_sp_full, ref_fb_full, ref_x_full) in enumerate(
        zip(bundle.test_ref_banks, bundle.test_ref_feature_bundles, bundle.test_ref_feature_matrices)
    ):
        # Compute full-bank Oracle SW2 distance matrix once per bank; nested sub-banks slice columns [:ref_sz]
        orc_dist_full = oracle.oracle_distance_matrix(
            te_q_sp.histories, ref_sp_full.histories, key_q="test_query", key_r=f"test_ref_bank{bank_id}"
        )

        # Compute full-bank distance matrix for every method once per bank
        dist_full_by_method: Dict[str, Optional[np.ndarray]] = {}
        for m_name in methods_all:
            dist_full_by_method[m_name] = compute_fixed_or_learned_distance_matrix(
                method=m_name,
                query_bundle=bundle.feature_bundles["test_query"],
                ref_bundle=ref_fb_full,
                x_query=bundle.feature_matrices["test_query"],
                x_ref=ref_x_full,
                model=trained_models.get(m_name),
                oracle_dist_matrix=orc_dist_full if m_name == "M6_posterior_oracle" else None,
                device=device,
            )

        for ref_sz in ref_sizes:
            sub_ref_sp, _, _ = subset_split_and_bundle(ref_sp_full, ref_fb_full, ref_x_full, ref_sz)
            orc_dist = orc_dist_full[:, :ref_sz]
            te_tensors = build_single_traj_score_tensors(
                query_futures=te_q_sp.futures,
                ref_futures=sub_ref_sp.futures,
                H=int(bundle.generator.H),
                C_Y=int(bundle.generator.C_Y),
                temporal_lags=sc_cfg["temporal_lags"],
                normalize_per_lag=bool(sc_cfg.get("normalize_per_lag", True)),
                include_cross_variable=False,
                vs_p=float(sc_cfg["vs_p"]),
                es_beta=float(sc_cfg["es_beta"]),
                device=device,
            )

            # Determine matched N_eff targets for this reference size
            if ref_sz == full_ref_size and matched_neff_override is not None:
                neff_targets = [int(x) for x in matched_neff_override]
            else:
                neff_targets = [int(round(ref_sz * r)) for r in ratios]

            for m_name in methods_all:
                d_full = dist_full_by_method[m_name]
                d_mat = None if d_full is None else d_full[:, :ref_sz]

                # Structural alignment metrics relative to P(Y | X) Oracle SW2
                if d_mat is not None:
                    ks_use = [k for k in top_ks if k < ref_sz]
                    align = compute_full_alignment_suite(d_mat, orc_dist, ks=ks_use)
                    sp_q = align["distance_spearman"]
                    r10_q = align.get("recall_at_10", np.full(len(te_q_sp), np.nan))
                    r30_q = align.get("recall_at_30", np.full(len(te_q_sp), np.nan))
                    r50_q = align.get("recall_at_50", np.full(len(te_q_sp), np.nan))
                    j30_q = align.get("jaccard_at_30", np.full(len(te_q_sp), np.nan))
                else:
                    sp_q = np.zeros(len(te_q_sp), dtype=np.float64)
                    r10_q = np.full(len(te_q_sp), min(10, ref_sz) / float(ref_sz))
                    r30_q = np.full(len(te_q_sp), min(30, ref_sz) / float(ref_sz))
                    r50_q = np.full(len(te_q_sp), min(50, ref_sz) / float(ref_sz))
                    j30_q = np.full(len(te_q_sp), np.nan)

                def _eval_weights(regime_name: str, target_neff_val: float, w_np: np.ndarray, neff_vec: np.ndarray, max_err: float) -> None:
                    sw2_q = oracle.local_sw2(w_np, sub_ref_sp.futures, rec_test_q.quantiles_nml, device=device)
                    m_hat = empirical_variogram_moments(w_np, sub_ref_sp.futures, vs_pairs, p=float(sc_cfg["vs_p"]))
                    lvs_q = np.sum(vs_pairs.weights[None, :] * ((m_hat - m_true_test) ** 2), axis=1)

                    with torch.no_grad():
                        w_t = torch.as_tensor(w_np, dtype=torch.float64, device=device)
                        obs_es_q = energy_score_loss_batch(w_t, te_tensors.d_qr, te_tensors.d_rr).cpu().numpy()
                        obs_vs_q = variogram_score_loss_batch(w_t, te_tensors.g_q, te_tensors.g_r, te_tensors.v_ab).cpu().numpy()
                    obs_comb_q = 0.5 * (obs_es_q / (s_es + score_eps)) + 0.5 * (obs_vs_q / (s_vs + score_eps))

                    bank_summary_rows.append(
                        {
                            "scenario": bundle.scenario,
                            "seed": bundle.seed,
                            "bank_id": int(bank_id),
                            "ref_size": int(ref_sz),
                            "method": m_name,
                            "regime": regime_name,
                            "target_neff": float(target_neff_val),
                            "selected_tau": float(selected_tau_by_method[m_name]),
                            "actual_neff_mean": float(np.mean(neff_vec)),
                            "actual_neff_std": float(np.std(neff_vec)),
                            "neff_max_abs_err": float(max_err),
                            "local_sw2": float(np.mean(sw2_q)),
                            "local_vs_discrepancy": float(np.mean(lvs_q)),
                            "distance_spearman": float(np.nanmean(sp_q)),
                            "recall_at_10": float(np.nanmean(r10_q)),
                            "recall_at_30": float(np.nanmean(r30_q)),
                            "recall_at_50": float(np.nanmean(r50_q)),
                            "jaccard_at_30": float(np.nanmean(j30_q)),
                            "obs_es": float(np.mean(obs_es_q)),
                            "obs_vs": float(np.mean(obs_vs_q)),
                            "obs_combined": float(np.mean(obs_comb_q)),
                        }
                    )

                    # Store per-query & entropy breakdown for full ref_size primary regimes
                    if ref_sz == full_ref_size:
                        for eg in ("low", "medium", "high"):
                            mask = ent_group == eg
                            entropy_rows.append(
                                {
                                    "scenario": bundle.scenario,
                                    "seed": bundle.seed,
                                    "bank_id": int(bank_id),
                                    "ref_size": int(ref_sz),
                                    "method": m_name,
                                    "regime": regime_name,
                                    "entropy_group": eg,
                                    "n_queries": int(np.sum(mask)),
                                    "entropy_mean": float(np.mean(ent_test[mask])),
                                    "actual_neff_mean": float(np.mean(neff_vec[mask])),
                                    "local_sw2": float(np.mean(sw2_q[mask])),
                                    "local_vs_discrepancy": float(np.mean(lvs_q[mask])),
                                    "distance_spearman": float(np.nanmean(sp_q[mask])),
                                    "recall_at_30": float(np.nanmean(r30_q[mask])),
                                }
                            )
                        # Save full per-query records for primary 8 methods (for exact 3-level hierarchical bootstrap!)
                        if m_name in cfg["methods"]["primary"] and regime_name in (
                            f"matched_neff_{neff_targets[0]}",
                            f"matched_neff_{neff_targets[-1]}",
                            "natural_softmax",
                            "uniform_fixed",
                        ):
                            for qi in range(len(te_q_sp)):
                                per_query_rows.append(
                                    {
                                        "scenario": bundle.scenario,
                                        "seed": bundle.seed,
                                        "bank_id": int(bank_id),
                                        "query_idx": qi,
                                        "entropy_group": str(ent_group[qi]),
                                        "method": m_name,
                                        "regime": regime_name,
                                        "local_sw2": float(sw2_q[qi]),
                                        "local_vs_discrepancy": float(lvs_q[qi]),
                                        "recall_at_30": float(r30_q[qi]),
                                        "distance_spearman": float(sp_q[qi]),
                                        "obs_es": float(obs_es_q[qi]),
                                        "obs_vs": float(obs_vs_q[qi]),
                                        "n_eff": float(neff_vec[qi]),
                                    }
                                )

                # Regime 1: M7_uniform (fixed 1/N_ref weights)
                if m_name == "M7_uniform":
                    w_u = np.full((len(te_q_sp), ref_sz), 1.0 / float(ref_sz), dtype=np.float64)
                    neff_u = np.full(len(te_q_sp), float(ref_sz), dtype=np.float64)
                    _eval_weights("uniform_fixed", float(ref_sz), w_u, neff_u, 0.0)
                    # Also record uniform_fixed under matched labels only for direct reference? No, keep regime explicit!
                    continue

                # Regime 2: Matched-N_eff targets (strictly controlled effective sample size)
                for tn in neff_targets:
                    res_m = compute_matched_neff_weights_verified(
                        d_mat, target_neff=float(tn), n_ref=ref_sz, neff_tol=neff_tol, dist_eps=dist_eps
                    )
                    if res_m["feasible"]:
                        _eval_weights(
                            f"matched_neff_{int(tn)}",
                            float(tn),
                            res_m["weights"],
                            res_m["neff"],
                            res_m["max_abs_err"],
                        )

                # Regime 3: Natural Softmax weights (tau selected strictly on Calibration single-trajectory score)
                if ref_sz == full_ref_size:
                    d_norm = normalize_distance_rows_median(d_mat, eps=dist_eps)
                    w_nat, neff_nat = compute_full_softmax_weights(
                        d_norm,
                        tau=float(selected_tau_by_method[m_name]),
                        query_episode_ids=te_q_sp.episode_ids,
                        ref_episode_ids=sub_ref_sp.episode_ids,
                    )
                    _eval_weights("natural_softmax", float("nan"), w_nat, neff_nat, 0.0)

    return {
        "bank_summary": bank_summary_rows,
        "per_query": per_query_rows,
        "entropy_summary": entropy_rows,
    }
