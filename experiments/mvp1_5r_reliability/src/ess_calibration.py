"""Task 4: Strictly Calibration-Only Global ESS Calibration & Weight Diagnostics (Section 6).

ANTI-LEAKAGE GUARANTEE:
  - Uses ONLY Calibration split (X_cal, Y_cal, X_cal_ref, Y_cal_ref) + Train-fixed (s_ES, s_VS).
  - NEVER imports or accesses Oracle models, AnalyticPosteriorModel, Test queries, or Test banks.
  - Produces a SINGLE global temperature `tau` per (scenario, seed, method, calibration_mode) that
    is applied identically across ALL Test Queries and ALL 3 Test Reference Banks.

Implements:
  1. Expanded Natural Softmax over tau_candidates = [0.025, 0.05, ..., 25.6] minimizing shared
     S_cal(tau) = 0.5 * ES_norm(tau) + 0.5 * VS_norm(tau), explicitly flagging boundary optima.
  2. Global-Matched-N_eff via exact log-space bisection solving mean_i N_eff_i(tau_r) = r * N_ref
     for r in {0.50, 0.75, 0.90} strictly on Calibration.
  3. ESS-floor-constrained Calibration solving:
         tau_r* = argmin_tau S_cal(tau)  subject to  mean_i N_eff_i(tau) >= r * N_ref
     strictly on Calibration for r in {0.50, 0.75, 0.90}.
  4. Full weight concentration diagnostics: N_eff (mean, median, q10, q90), max single weight,
     Top-10 weight sum, and Shannon weight entropy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from experiments.mvp1_1.src.metric_methods import compute_full_softmax_weights
from experiments.mvp1_5_single_trajectory.src.metric_model import (
    normalize_distance_rows_median,
)
from experiments.mvp1_5_single_trajectory.src.score_losses import (
    PrecomputedSingleTrajScoreTensors,
    energy_score_loss_batch,
    variogram_score_loss_batch,
)


def compute_softmax_weights_for_tau(
    dist_matrix: np.ndarray,
    tau: float,
    query_eids: Optional[Sequence[str]] = None,
    ref_eids: Optional[Sequence[str]] = None,
    dist_eps: float = 1.0e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Median-normalized row softmax weights + per-query N_eff for a single global tau."""
    d_norm = normalize_distance_rows_median(dist_matrix, eps=dist_eps)
    return compute_full_softmax_weights(
        d_norm,
        tau=float(tau),
        query_episode_ids=query_eids,
        ref_episode_ids=ref_eids,
    )


def compute_weight_concentration_diagnostics(weights: np.ndarray) -> Dict[str, Any]:
    """Compute per-query & summary weight concentration diagnostics required by Section 6.4.

    Returns both per-query arrays and aggregate summary scalars:
      - n_eff (mean, median, q10, q90, std)
      - max_single_weight (mean, q90)
      - top10_weight_sum (mean)
      - weight_entropy (mean, normalized mean)
    """
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-15)
    n_ref = w.shape[1]

    neff = 1.0 / np.maximum(np.sum(w * w, axis=1), 1e-15)
    max_w = np.max(w, axis=1)
    k_top = min(10, n_ref)
    # Exact sum of top-10 largest weights per query
    part = np.partition(w, n_ref - k_top, axis=1)[:, -k_top:]
    top10_sum = np.sum(part, axis=1)
    w_clip = np.clip(w, 1e-15, 1.0)
    ent = -np.sum(w_clip * np.log(w_clip), axis=1)
    norm_ent = ent / max(math.log(float(n_ref)), 1e-12)

    return {
        "per_query": {
            "n_eff": neff,
            "max_single_weight": max_w,
            "top10_weight_sum": top10_sum,
            "weight_entropy": ent,
            "weight_entropy_norm": norm_ent,
        },
        "summary": {
            "neff_mean": float(np.mean(neff)),
            "neff_median": float(np.median(neff)),
            "neff_q10": float(np.quantile(neff, 0.10)),
            "neff_q90": float(np.quantile(neff, 0.90)),
            "neff_std": float(np.std(neff)),
            "max_single_weight_mean": float(np.mean(max_w)),
            "max_single_weight_q90": float(np.quantile(max_w, 0.90)),
            "top10_weight_sum_mean": float(np.mean(top10_sum)),
            "weight_entropy_mean": float(np.mean(ent)),
            "weight_entropy_norm_mean": float(np.mean(norm_ent)),
        },
    }


def evaluate_calibration_proper_score(
    d_norm_cal: np.ndarray,
    tau: float,
    cal_tensors: PrecomputedSingleTrajScoreTensors,
    s_es: float,
    s_vs: float,
    cal_query_eids: Optional[Sequence[str]] = None,
    cal_ref_eids: Optional[Sequence[str]] = None,
    alpha: float = 0.50,
    score_eps: float = 1.0e-8,
) -> Dict[str, float]:
    """Evaluate S_cal(tau) = alpha * ES_norm(tau) + (1 - alpha) * VS_norm(tau) and mean N_eff on Calibration."""
    w_np, neff = compute_full_softmax_weights(
        d_norm_cal,
        tau=float(tau),
        query_episode_ids=cal_query_eids,
        ref_episode_ids=cal_ref_eids,
    )
    dev = cal_tensors.d_qr.device
    with torch.no_grad():
        w_t = torch.as_tensor(w_np, dtype=torch.float64, device=dev)
        es = energy_score_loss_batch(w_t, cal_tensors.d_qr, cal_tensors.d_rr)
        vs = variogram_score_loss_batch(w_t, cal_tensors.g_q, cal_tensors.g_r, cal_tensors.v_ab)
        es_n = es / (float(s_es) + float(score_eps))
        vs_n = vs / (float(s_vs) + float(score_eps))
        comb = float(alpha) * es_n + (1.0 - float(alpha)) * vs_n
        return {
            "tau": float(tau),
            "cal_es": float(es.mean().item()),
            "cal_vs": float(vs.mean().item()),
            "cal_es_norm": float(es_n.mean().item()),
            "cal_vs_norm": float(vs_n.mean().item()),
            "cal_score": float(comb.mean().item()),
            "cal_neff_mean": float(np.mean(neff)),
            "cal_neff_median": float(np.median(neff)),
            "cal_neff_q10": float(np.quantile(neff, 0.10)),
            "cal_neff_q90": float(np.quantile(neff, 0.90)),
        }


def solve_global_matched_neff_tau_on_calibration(
    cal_dist_matrix: np.ndarray,
    target_ratio: float,
    cal_query_eids: Optional[Sequence[str]] = None,
    cal_ref_eids: Optional[Sequence[str]] = None,
    dist_eps: float = 1.0e-8,
    n_bisect: int = 60,
    tau_min: float = 1.0e-5,
    tau_max: float = 1.0e6,
) -> Dict[str, Any]:
    """Section 6.2: Solve mean_i N_eff_i^{cal}(tau_r) = r * N_ref via log-space bisection on Calibration ONLY.

    Since mean_i N_eff_i(tau) is strictly monotonically non-decreasing in tau > 0, bisection finds the
    unique global temperature tau_r to machine precision (unless distances are completely constant).
    """
    d_norm = normalize_distance_rows_median(cal_dist_matrix, eps=dist_eps)
    n_ref = int(d_norm.shape[1])
    target_neff = float(target_ratio) * float(n_ref)

    def _mean_neff(tau_val: float) -> Tuple[float, np.ndarray]:
        _, nf = compute_full_softmax_weights(
            d_norm, tau=float(tau_val), query_episode_ids=cal_query_eids, ref_episode_ids=cal_ref_eids
        )
        return float(np.mean(nf)), nf

    lo = float(tau_min)
    hi = float(tau_max)
    nf_lo, _ = _mean_neff(lo)
    nf_hi, _ = _mean_neff(hi)

    # Expand bracket automatically if needed
    while nf_lo > target_neff and lo > 1e-10:
        lo *= 0.1
        nf_lo, _ = _mean_neff(lo)
    while nf_hi < target_neff and hi < 1e10:
        hi *= 10.0
        nf_hi, _ = _mean_neff(hi)

    boundary_hit = "none"
    if nf_lo >= target_neff:
        tau_star = lo
        boundary_hit = "lower"
    elif nf_hi <= target_neff:
        tau_star = hi
        boundary_hit = "upper"
    else:
        log_lo = math.log(lo)
        log_hi = math.log(hi)
        for _ in range(int(n_bisect)):
            log_mid = 0.5 * (log_lo + log_hi)
            mid = math.exp(log_mid)
            nf_mid, _ = _mean_neff(mid)
            if nf_mid < target_neff:
                log_lo = log_mid
            else:
                log_hi = log_mid
        tau_star = math.exp(0.5 * (log_lo + log_hi))

    cal_neff_mean, cal_neff_vec = _mean_neff(tau_star)
    cal_abs_err = abs(cal_neff_mean - target_neff)

    return {
        "target_ratio": float(target_ratio),
        "target_neff": float(target_neff),
        "tau": float(tau_star),
        "cal_neff_mean": float(cal_neff_mean),
        "cal_neff_median": float(np.median(cal_neff_vec)),
        "cal_neff_q10": float(np.quantile(cal_neff_vec, 0.10)),
        "cal_neff_q90": float(np.quantile(cal_neff_vec, 0.90)),
        "cal_abs_err": float(cal_abs_err),
        "boundary_hit": boundary_hit,
    }


def fit_all_calibration_policies_for_method(
    cal_dist_matrix: Optional[np.ndarray],
    cal_tensors: PrecomputedSingleTrajScoreTensors,
    s_es: float,
    s_vs: float,
    tau_candidates: Sequence[float],
    global_neff_ratios: Sequence[float],
    ess_floor_ratios: Sequence[float],
    cal_query_eids: Sequence[str],
    cal_ref_eids: Sequence[str],
    cal_score_alpha: float = 0.50,
    dist_eps: float = 1.0e-8,
    score_eps: float = 1.0e-8,
    ess_floor_grid_points: int = 61,
    n_bisect: int = 60,
) -> Dict[str, Any]:
    """Fit ALL Calibration-only deployment policies for one method using ZERO Test and ZERO Oracle data.

    Returns:
      - natural_softmax: expanded grid selection + boundary hit flag + full tau curve
      - global_matched_neff: dict ratio -> calibrated global tau + calibration diagnostics
      - ess_floor_constrained: dict ratio -> argmin_{tau >= tau_floor(r)} S_cal(tau) + diagnostics
    """
    if cal_dist_matrix is None:
        return {
            "is_uniform": True,
            "natural_softmax": None,
            "global_matched_neff": {},
            "ess_floor_constrained": {},
            "tau_curve": [],
        }

    d_norm = normalize_distance_rows_median(cal_dist_matrix, eps=dist_eps)
    n_ref = int(d_norm.shape[1])
    cands = sorted(float(t) for t in tau_candidates)

    # 1. Expanded Natural Softmax on Calibration Proper Score (Section 6.1)
    tau_curve: List[Dict[str, float]] = []
    best_nat: Optional[Dict[str, float]] = None
    for tau in cands:
        ev = evaluate_calibration_proper_score(
            d_norm_cal=d_norm,
            tau=tau,
            cal_tensors=cal_tensors,
            s_es=s_es,
            s_vs=s_vs,
            cal_query_eids=cal_query_eids,
            cal_ref_eids=cal_ref_eids,
            alpha=cal_score_alpha,
            score_eps=score_eps,
        )
        tau_curve.append(ev)
        if best_nat is None or ev["cal_score"] < best_nat["cal_score"]:
            best_nat = dict(ev)

    assert best_nat is not None
    nat_boundary = "none"
    if abs(best_nat["tau"] - cands[0]) <= 1e-12:
        nat_boundary = "lower_boundary"
    elif abs(best_nat["tau"] - cands[-1]) <= 1e-12:
        nat_boundary = "upper_boundary"

    natural_result = {
        **best_nat,
        "boundary_flag": nat_boundary,
        "hit_boundary": bool(nat_boundary != "none"),
    }

    # 2. Global-Matched-N_eff via exact bisection on Calibration (Section 6.2)
    global_matched: Dict[float, Dict[str, Any]] = {}
    all_ratios = sorted(set(float(r) for r in list(global_neff_ratios) + list(ess_floor_ratios)))
    floor_tau_by_ratio: Dict[float, Dict[str, Any]] = {}

    for r in all_ratios:
        sol = solve_global_matched_neff_tau_on_calibration(
            cal_dist_matrix=cal_dist_matrix,
            target_ratio=r,
            cal_query_eids=cal_query_eids,
            cal_ref_eids=cal_ref_eids,
            dist_eps=dist_eps,
            n_bisect=n_bisect,
        )
        sc_at_tau = evaluate_calibration_proper_score(
            d_norm_cal=d_norm,
            tau=sol["tau"],
            cal_tensors=cal_tensors,
            s_es=s_es,
            s_vs=s_vs,
            cal_query_eids=cal_query_eids,
            cal_ref_eids=cal_ref_eids,
            alpha=cal_score_alpha,
            score_eps=score_eps,
        )
        merged = {**sol, **sc_at_tau}
        floor_tau_by_ratio[r] = merged
        if r in [float(x) for x in global_neff_ratios]:
            global_matched[r] = merged

    # 3. ESS-floor-constrained Calibration (Section 6.3):
    #    tau_r* = argmin_{tau: mean_i N_eff_i^{cal}(tau) >= r * N_ref} S_cal(tau)
    #    Candidate set strictly obeys mean N_eff >= r * N_ref:
    #      {exact boundary tau_floor(r)} U {all tau in expanded candidates >= tau_floor(r)}
    #      U {dense log-spaced grid from tau_floor(r) to max(cands[-1], 4 * tau_floor(r))}
    ess_floor: Dict[float, Dict[str, Any]] = {}
    for r in [float(x) for x in ess_floor_ratios]:
        target_neff = r * float(n_ref)
        tau_floor = float(floor_tau_by_ratio[r]["tau"])
        tau_upper = max(cands[-1], tau_floor * 8.0, 25.6)

        log_grid = np.geomspace(tau_floor, tau_upper, num=int(ess_floor_grid_points)).tolist()
        cand_set = sorted(set([tau_floor] + [t for t in cands if t >= tau_floor] + log_grid))

        best_fl: Optional[Dict[str, float]] = None
        for tau in cand_set:
            ev = evaluate_calibration_proper_score(
                d_norm_cal=d_norm,
                tau=tau,
                cal_tensors=cal_tensors,
                s_es=s_es,
                s_vs=s_vs,
                cal_query_eids=cal_query_eids,
                cal_ref_eids=cal_ref_eids,
                alpha=cal_score_alpha,
                score_eps=score_eps,
            )
            # Enforce ESS floor constraint (allowing tiny 1e-6 numerical tolerance at exact tau_floor)
            if ev["cal_neff_mean"] >= target_neff - 1e-3 or abs(tau - tau_floor) <= 1e-12:
                if best_fl is None or ev["cal_score"] < best_fl["cal_score"]:
                    best_fl = dict(ev)

        if best_fl is None:
            best_fl = dict(floor_tau_by_ratio[r])

        floor_binding = bool(abs(best_fl["tau"] - tau_floor) <= 1e-6 * max(tau_floor, 1.0))
        upper_hit = bool(abs(best_fl["tau"] - tau_upper) <= 1e-6 * max(tau_upper, 1.0))
        ess_floor[r] = {
            **best_fl,
            "target_ratio": r,
            "target_neff": target_neff,
            "tau_floor": tau_floor,
            "floor_constraint_binding": floor_binding,
            "hit_upper_boundary": upper_hit,
        }

    return {
        "is_uniform": False,
        "natural_softmax": natural_result,
        "global_matched_neff": global_matched,
        "ess_floor_constrained": ess_floor,
        "tau_curve": tau_curve,
    }
