"""Task 2: High-Precision Oracle Convergence Audit & Full Test-Set Precision Re-Evaluation (Section 4).

Implements:
  1. Small-scale high-precision convergence audit up to M=2048, L=8192 across all 4 scenarios
     and 3 independent projection seeds [20261201, 20261202, 20261203], with nested V_M subset V_{2M}
     and explicit Scenario D tail-vs-core error decomposition.
  2. Full test-set re-evaluation on FIXED model weights (repaired + untouched MVP-1.5) for
     M0_euclidean, M2_concat_euclidean, M3_es_only, M4_vs_only, M5_es_vs, M7_uniform at:
       - Original (M=256, L=1024)
       - High (M=512, L=2048)
       - Higher (M=1024, L=4096)
     across all 3 independent projection seeds + exact squared-mean pooled projection results.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from experiments.mvp1_2_oracle_validation.src.analytic_sliced_wasserstein import (
    make_quantile_grid,
)
from experiments.mvp1_2_oracle_validation.src.distance_alignment import (
    compute_topk_jaccard,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.neighbor_evaluation import (
    compute_full_alignment_suite,
)
from experiments.mvp1_5_single_trajectory.src.data import MVP15DatasetBundle
from experiments.mvp1_5_single_trajectory.src.evaluation import (
    compute_matched_neff_weights_verified,
)
from experiments.mvp1_5_single_trajectory.src.metric_model import (
    compute_fixed_or_learned_distance_matrix,
)
from experiments.mvp1_5r_reliability.src.streaming_oracle import (
    StreamingPosteriorOracle,
    pool_sw2_across_projection_seeds,
)


def _compute_tail_vs_core_quantile_error(
    oracle: StreamingPosteriorOracle,
    X_q: np.ndarray,
    M: int,
    L_src: int,
    L_ref: int,
    tail_alpha: float = 0.05,
) -> Dict[str, float]:
    """Streaming quantile-grid interpolation error (overall, core, and 5% tail) vs L_ref at fixed M."""
    u_src = make_quantile_grid(int(L_src))
    u_ref = make_quantile_grid(int(L_ref))
    tail_mask = (u_ref <= tail_alpha) | (u_ref >= 1.0 - tail_alpha)
    core_mask = ~tail_mask

    idx_hi = np.clip(np.searchsorted(u_src, u_ref, side="right"), 1, int(L_src) - 1)
    idx_lo = idx_hi - 1
    t_interp = (u_ref - u_src[idx_lo]) / np.maximum(u_src[idx_hi] - u_src[idx_lo], 1e-15)

    q_post = oracle.posterior_model.posterior_prob(X_q)
    pp = oracle._full_proj_params
    use_gpu = oracle.device.type == "cuda" and torch.cuda.is_available()

    if pp.is_scale_factorable and pp.unit_scales is not None:
        from experiments.mvp1_2_oracle_validation.src.posterior_quantile import _bisect_unit_scale_mixture

        z_src, _, _, _ = _bisect_unit_scale_mixture(
            q_post, pp.unit_scales, pp.nus, u_src, oracle.bisection_iterations, min(oracle.cdf_tolerance, 1e-10), 30
        )
        z_ref, _, _, _ = _bisect_unit_scale_mixture(
            q_post, pp.unit_scales, pp.nus, u_ref, oracle.bisection_iterations, min(oracle.cdf_tolerance, 1e-10), 30
        )
        if int(L_src) == int(L_ref):
            z_hat = z_src
        else:
            z_hat = z_src[:, idx_lo] + t_interp[None, :] * (z_src[:, idx_hi] - z_src[:, idx_lo])
        diff = z_hat - z_ref
        # Projection scale factor cancels in relative norm!
        all_rel = float(np.linalg.norm(diff) / max(float(np.linalg.norm(z_ref)), 1e-12))
        core_rel = float(np.linalg.norm(diff[:, core_mask]) / max(float(np.linalg.norm(z_ref[:, core_mask])), 1e-12))
        tail_rel = float(np.linalg.norm(diff[:, tail_mask]) / max(float(np.linalg.norm(z_ref[:, tail_mask])), 1e-12))
        return {"quantile_rel_err": all_rel, "core_quantile_rel_err": core_rel, "tail_quantile_rel_err": tail_rel}

    # Streaming over small projection chunks for non-factorable scenarios
    m_chunk = 32
    num_all = num_core = num_tail = 0.0
    den_all = den_core = den_tail = 0.0
    for m0 in range(0, int(M), m_chunk):
        m1 = min(m0 + m_chunk, int(M))
        pp_c = oracle._slice_proj_params(m0, m1)
        lo_s, hi_s = oracle._component_brackets(pp_c, u_src)
        q_s, _ = oracle._invert_chunk(q_post, pp_c, u_src, lo_s, hi_s, use_gpu)
        q_s_np = q_s.cpu().numpy() if use_gpu else q_s
        del q_s

        lo_r, hi_r = oracle._component_brackets(pp_c, u_ref)
        q_r, _ = oracle._invert_chunk(q_post, pp_c, u_ref, lo_r, hi_r, use_gpu)
        q_r_np = q_r.cpu().numpy() if use_gpu else q_r
        del q_r

        if int(L_src) == int(L_ref):
            q_hat = q_s_np
        else:
            q_hat = q_s_np[:, :, idx_lo] + t_interp[None, None, :] * (q_s_np[:, :, idx_hi] - q_s_np[:, :, idx_lo])
        diff = q_hat - q_r_np
        num_all += float(np.sum(diff * diff))
        den_all += float(np.sum(q_r_np * q_r_np))
        num_core += float(np.sum(diff[:, :, core_mask] ** 2))
        den_core += float(np.sum(q_r_np[:, :, core_mask] ** 2))
        num_tail += float(np.sum(diff[:, :, tail_mask] ** 2))
        den_tail += float(np.sum(q_r_np[:, :, tail_mask] ** 2))
        del q_s_np, q_r_np, q_hat, diff

    return {
        "quantile_rel_err": float(np.sqrt(num_all / max(den_all, 1e-24))),
        "core_quantile_rel_err": float(np.sqrt(num_core / max(den_core, 1e-24))),
        "tail_quantile_rel_err": float(np.sqrt(num_tail / max(den_tail, 1e-24))),
    }


def run_small_scale_high_precision_audit(
    generator,
    X_q: np.ndarray,
    X_r: np.ndarray,
    M_grid: Sequence[int],
    L_grid: Sequence[int],
    ref_M: int,
    ref_L: int,
    projection_seeds: Sequence[int],
    device: torch.device,
) -> pd.DataFrame:
    """Section 4.1 small-scale high-precision convergence audit up to M=2048, L=8192 across 3 projection seeds."""
    m_grid_s = sorted(int(x) for x in M_grid)
    l_grid_s = sorted(int(x) for x in L_grid)
    ref_m = int(ref_M)
    ref_l = int(ref_L)
    if ref_m not in m_grid_s:
        m_grid_s.append(ref_m)
    if ref_l not in l_grid_s:
        l_grid_s.append(ref_l)

    rows: List[Dict[str, Any]] = []
    ref_mats_by_pseed: Dict[int, np.ndarray] = {}
    mats_by_ml_pseed: Dict[Tuple[int, int], List[np.ndarray]] = {}

    for pseed in projection_seeds:
        oracle = StreamingPosteriorOracle(
            generator=generator,
            max_projections=max(m_grid_s),
            projection_seed=int(pseed),
            device=device,
        )

        # Compute reference distance matrix (ref_M, ref_L) AND all M in m_grid_s at ref_L in ONE pass!
        t0 = time.perf_counter()
        d_at_ref_l, merr_ref = oracle.streaming_distance_matrices_nested(X_q, X_r, M_list=m_grid_s, L=ref_l)
        ref_elapsed = time.perf_counter() - t0
        d_ref = d_at_ref_l[ref_m]
        ref_mats_by_pseed[int(pseed)] = d_ref
        frob_ref = max(float(np.linalg.norm(d_ref, ord="fro")), 1e-12)

        def _append_row(sweep: str, m_val: int, l_val: int, d_mat: np.ndarray, q_errs: Dict[str, float], merr: float, sec: float) -> None:
            sw2_rel = float(np.linalg.norm(d_mat - d_ref, ord="fro") / frob_ref)
            rhos = [float(spearmanr(d_mat[i], d_ref[i]).statistic) for i in range(d_mat.shape[0])]
            j30 = float(np.mean(compute_topk_jaccard(d_mat, d_ref, k=min(30, d_mat.shape[1] - 1))))
            rows.append(
                {
                    "scenario": generator.scenario_name,
                    "projection_seed": str(int(pseed)),
                    "sweep_type": sweep,
                    "M": int(m_val),
                    "L": int(l_val),
                    "ref_M": ref_m,
                    "ref_L": ref_l,
                    "sw2_rel_err": sw2_rel,
                    "spearman_vs_ref": float(np.nanmean(rhos)),
                    "top30_jaccard_vs_ref": j30,
                    "quantile_emb_rel_err": q_errs["quantile_rel_err"],
                    "core_quantile_rel_err": q_errs["core_quantile_rel_err"],
                    "tail_quantile_rel_err": q_errs["tail_quantile_rel_err"],
                    "max_cdf_error": float(merr),
                    "elapsed_sec": float(sec),
                }
            )
            mats_by_ml_pseed.setdefault((int(m_val), int(l_val)), []).append(d_mat)

        # Sweep 1: All (M, L) diagonal / main levels + full L sweep at ref_M + M sweep at ref_L
        for m_val in m_grid_s:
            _append_row(
                f"M_sweep_at_L{ref_l}",
                m_val,
                ref_l,
                d_at_ref_l[m_val],
                {"quantile_rel_err": 0.0, "core_quantile_rel_err": 0.0, "tail_quantile_rel_err": 0.0},
                merr_ref,
                ref_elapsed,
            )

        for l_val in l_grid_s:
            if l_val == ref_l:
                continue
            t1 = time.perf_counter()
            d_at_l, merr_l = oracle.streaming_distance_matrices_nested(X_q, X_r, M_list=m_grid_s, L=l_val)
            dt = time.perf_counter() - t1
            q_errs = _compute_tail_vs_core_quantile_error(oracle, X_q, M=min(256, max(m_grid_s)), L_src=l_val, L_ref=ref_l)
            for m_val in m_grid_s:
                _append_row(f"grid_M{m_val}_L{l_val}", m_val, l_val, d_at_l[m_val], q_errs, merr_l, dt)

    # Pooled across all projection seeds via exact sqrt(mean(SW2^2)) (Section 4.3)
    d_ref_pooled = pool_sw2_across_projection_seeds(list(ref_mats_by_pseed.values()))
    frob_ref_pooled = max(float(np.linalg.norm(d_ref_pooled, ord="fro")), 1e-12)
    for (m_val, l_val), mat_list in sorted(mats_by_ml_pseed.items()):
        if len(mat_list) != len(projection_seeds):
            continue
        d_pool = pool_sw2_across_projection_seeds(mat_list)
        sw2_rel = float(np.linalg.norm(d_pool - d_ref_pooled, ord="fro") / frob_ref_pooled)
        rhos = [float(spearmanr(d_pool[i], d_ref_pooled[i]).statistic) for i in range(d_pool.shape[0])]
        j30 = float(np.mean(compute_topk_jaccard(d_pool, d_ref_pooled, k=min(30, d_pool.shape[1] - 1))))
        rows.append(
            {
                "scenario": generator.scenario_name,
                "projection_seed": "pooled_sq_mean",
                "sweep_type": "pooled_grid",
                "M": int(m_val),
                "L": int(l_val),
                "ref_M": ref_m,
                "ref_L": ref_l,
                "sw2_rel_err": sw2_rel,
                "spearman_vs_ref": float(np.nanmean(rhos)),
                "top30_jaccard_vs_ref": j30,
                "quantile_emb_rel_err": float("nan"),
                "core_quantile_rel_err": float("nan"),
                "tail_quantile_rel_err": float("nan"),
                "max_cdf_error": float("nan"),
                "elapsed_sec": 0.0,
            }
        )

    # Cross-seed projection dispersion at each (M, L)
    return pd.DataFrame(rows)


def evaluate_oracle_precision_for_seed(
    bundle: MVP15DatasetBundle,
    trained_models: Dict[str, Any],
    levels_cfg: Dict[str, Dict[str, int]],
    projection_seeds: Sequence[int],
    focus_methods: Sequence[str],
    matched_neff_targets: Sequence[int],
    top_ks: Sequence[int],
    dist_eps: float,
    neff_tol: float,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Re-evaluate fixed model weights at Original(256,1024), High(512,2048), Higher(1024,4096) x 3 proj seeds.

    Returns:
      - bank_level_df: per-(level, projection_seed, bank_id, method, regime) summary metrics
      - per_query_df: per-query Local SW2 for each (level, projection_seed, bank_id, method, regime)
        needed for paired statistical tests & pooled projection analysis.
    """
    te_q_sp = bundle.splits["test_query"]
    n_q = len(te_q_sp)
    n_banks = len(bundle.test_ref_banks)
    ref_sz = len(bundle.test_ref_banks[0])

    # Precompute method distance matrices and Matched-N_eff weights ONCE per bank (independent of Oracle!)
    dist_by_bank: List[Dict[str, Optional[np.ndarray]]] = []
    weights_by_bank: List[Dict[str, np.ndarray]] = []
    meta_by_weight_key: Dict[str, Tuple[str, str, float]] = {}

    for bank_id, (ref_sp, ref_fb, ref_x) in enumerate(
        zip(bundle.test_ref_banks, bundle.test_ref_feature_bundles, bundle.test_ref_feature_matrices)
    ):
        d_map: Dict[str, Optional[np.ndarray]] = {}
        w_map: Dict[str, np.ndarray] = {}
        for m_name in focus_methods:
            d_mat = compute_fixed_or_learned_distance_matrix(
                method=m_name,
                query_bundle=bundle.feature_bundles["test_query"],
                ref_bundle=ref_fb,
                x_query=bundle.feature_matrices["test_query"],
                x_ref=ref_x,
                model=trained_models.get(m_name),
                oracle_dist_matrix=None,
                device=device,
            )
            d_map[m_name] = d_mat

            if m_name == "M7_uniform":
                wk = f"{m_name}__uniform_fixed"
                w_map[wk] = np.full((n_q, ref_sz), 1.0 / float(ref_sz), dtype=np.float64)
                meta_by_weight_key[wk] = (m_name, "uniform_fixed", float(ref_sz))
            else:
                for tn in matched_neff_targets:
                    res = compute_matched_neff_weights_verified(
                        d_mat, target_neff=float(tn), n_ref=ref_sz, neff_tol=neff_tol, dist_eps=dist_eps
                    )
                    if res["feasible"]:
                        wk = f"{m_name}__matched_neff_{int(tn)}"
                        w_map[wk] = res["weights"]
                        meta_by_weight_key[wk] = (m_name, f"matched_neff_{int(tn)}", float(tn))
        dist_by_bank.append(d_map)
        weights_by_bank.append(w_map)

    max_M = max(int(v["M"]) for v in levels_cfg.values())
    bank_rows: List[Dict[str, Any]] = []
    per_query_rows: List[Dict[str, Any]] = []

    # Group levels by L so nested M values sharing L could be computed together if any,
    # and store per-pseed results to form exact squared-mean pooled results across projection seeds!
    # Storage: (level_name, bank_id, wk) -> list of (sw2_q, tail5_q, tail1_q)
    sw2_by_key_pseed: Dict[Tuple[str, int, str], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    orc_dist_by_level_bank_pseed: Dict[Tuple[str, int], List[np.ndarray]] = {}

    for pseed in projection_seeds:
        oracle = StreamingPosteriorOracle(
            generator=bundle.generator,
            max_projections=max_M,
            projection_seed=int(pseed),
            device=device,
        )
        for level_name, lv in levels_cfg.items():
            m_val = int(lv["M"])
            l_val = int(lv["L"])
            # Shared-query single-pass streaming across ALL 3 banks (eliminates 6x redundant query inversions!)
            orc_dists_banks, res_banks, merr_lv = oracle.streaming_eval_shared_query_all_banks(
                query_histories=te_q_sp.histories,
                bank_ref_histories=[ref_sp.histories for ref_sp in bundle.test_ref_banks],
                bank_ref_futures=[ref_sp.futures for ref_sp in bundle.test_ref_banks],
                bank_weight_dicts=weights_by_bank,
                M=m_val,
                L=l_val,
            )
            for bank_id in range(n_banks):
                orc_dist = orc_dists_banks[bank_id]
                res_m = res_banks[bank_id]
                orc_dist_by_level_bank_pseed.setdefault((level_name, bank_id), []).append(orc_dist)

                # Alignment suite per method
                align_by_method: Dict[str, Dict[str, np.ndarray]] = {}
                ks_use = [int(k) for k in top_ks if int(k) < ref_sz]
                for m_name in focus_methods:
                    d_mat = dist_by_bank[bank_id][m_name]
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

                for wk, (m_name, regime_name, target_neff) in meta_by_weight_key.items():
                    if wk not in res_m.local_sw2:
                        continue
                    sw2_q = res_m.local_sw2[wk]
                    t5_q = res_m.local_tail_sw2_5pct[wk]
                    t1_q = res_m.local_tail_sw2_1pct[wk]
                    al = align_by_method[m_name]

                    sw2_by_key_pseed.setdefault((level_name, bank_id, wk), []).append((sw2_q, t5_q, t1_q))

                    j30_arr = al.get("jaccard_at_30", np.full(n_q, np.nan))
                    j30_val = float(np.nanmean(j30_arr)) if np.any(np.isfinite(j30_arr)) else float("nan")
                    bank_rows.append(
                        {
                            "scenario": bundle.scenario,
                            "seed": int(bundle.seed),
                            "level": level_name,
                            "M": m_val,
                            "L": l_val,
                            "projection_seed": str(int(pseed)),
                            "bank_id": int(bank_id),
                            "method": m_name,
                            "regime": regime_name,
                            "target_neff": target_neff,
                            "local_sw2": float(np.mean(sw2_q)),
                            "local_tail_sw2_5pct": float(np.mean(t5_q)),
                            "local_tail_sw2_1pct": float(np.mean(t1_q)),
                            "distance_spearman": float(np.nanmean(al["distance_spearman"])),
                            "recall_at_10": float(np.nanmean(al.get("recall_at_10", np.nan))),
                            "recall_at_30": float(np.nanmean(al.get("recall_at_30", np.nan))),
                            "recall_at_50": float(np.nanmean(al.get("recall_at_50", np.nan))),
                            "jaccard_at_30": j30_val,
                            "max_cdf_error": float(merr_lv),
                        }
                    )

                    # Store per-query Local SW2 for core paired methods (M3_es_only, M5_es_vs) at matched_neff_100
                    if m_name in ("M3_es_only", "M5_es_vs") and regime_name == f"matched_neff_{int(matched_neff_targets[0])}":
                        for qi in range(n_q):
                            per_query_rows.append(
                                {
                                    "scenario": bundle.scenario,
                                    "seed": int(bundle.seed),
                                    "level": level_name,
                                    "M": m_val,
                                    "L": l_val,
                                    "projection_seed": str(int(pseed)),
                                    "bank_id": int(bank_id),
                                    "query_idx": qi,
                                    "method": m_name,
                                    "regime": regime_name,
                                    "local_sw2": float(sw2_q[qi]),
                                    "local_tail_sw2_5pct": float(t5_q[qi]),
                                    "local_tail_sw2_1pct": float(t1_q[qi]),
                                }
                            )

    # 3. Exact Squared-Mean Pooled Projection Results across all projection seeds (Section 4.3)
    for level_name, lv in levels_cfg.items():
        m_val = int(lv["M"])
        l_val = int(lv["L"])
        ks_use = [int(k) for k in top_ks if int(k) < ref_sz]
        for bank_id in range(n_banks):
            orc_pooled = pool_sw2_across_projection_seeds(orc_dist_by_level_bank_pseed[(level_name, bank_id)])
            align_pooled: Dict[str, Dict[str, np.ndarray]] = {}
            for m_name in focus_methods:
                d_mat = dist_by_bank[bank_id][m_name]
                if d_mat is not None:
                    align_pooled[m_name] = compute_full_alignment_suite(d_mat, orc_pooled, ks=ks_use)
                else:
                    align_pooled[m_name] = {
                        "distance_spearman": np.zeros(n_q, dtype=np.float64),
                        "recall_at_10": np.full(n_q, min(10, ref_sz) / float(ref_sz)),
                        "recall_at_30": np.full(n_q, min(30, ref_sz) / float(ref_sz)),
                        "recall_at_50": np.full(n_q, min(50, ref_sz) / float(ref_sz)),
                        "jaccard_at_30": np.full(n_q, np.nan),
                    }

            for wk, (m_name, regime_name, target_neff) in meta_by_weight_key.items():
                key3 = (level_name, bank_id, wk)
                if key3 not in sw2_by_key_pseed:
                    continue
                entries = sw2_by_key_pseed[key3]
                sw2_p = pool_sw2_across_projection_seeds([e[0] for e in entries])
                t5_p = pool_sw2_across_projection_seeds([e[1] for e in entries])
                t1_p = pool_sw2_across_projection_seeds([e[2] for e in entries])
                al = align_pooled[m_name]

                bank_rows.append(
                    {
                        "scenario": bundle.scenario,
                        "seed": int(bundle.seed),
                        "level": level_name,
                        "M": m_val * len(entries),
                        "L": l_val,
                        "projection_seed": "pooled_sq_mean",
                        "bank_id": int(bank_id),
                        "method": m_name,
                        "regime": regime_name,
                        "target_neff": target_neff,
                        "local_sw2": float(np.mean(sw2_p)),
                        "local_tail_sw2_5pct": float(np.mean(t5_p)),
                        "local_tail_sw2_1pct": float(np.mean(t1_p)),
                        "distance_spearman": float(np.nanmean(al["distance_spearman"])),
                        "recall_at_10": float(np.nanmean(al.get("recall_at_10", np.nan))),
                        "recall_at_30": float(np.nanmean(al.get("recall_at_30", np.nan))),
                        "recall_at_50": float(np.nanmean(al.get("recall_at_50", np.nan))),
                        "jaccard_at_30": float(np.nanmean(al.get("jaccard_at_30", np.nan))),
                        "max_cdf_error": float("nan"),
                    }
                )
                if m_name in ("M3_es_only", "M5_es_vs") and regime_name == f"matched_neff_{int(matched_neff_targets[0])}":
                    for qi in range(n_q):
                        per_query_rows.append(
                            {
                                "scenario": bundle.scenario,
                                "seed": int(bundle.seed),
                                "level": level_name,
                                "M": m_val * len(entries),
                                "L": l_val,
                                "projection_seed": "pooled_sq_mean",
                                "bank_id": int(bank_id),
                                "query_idx": qi,
                                "method": m_name,
                                "regime": regime_name,
                                "local_sw2": float(sw2_p[qi]),
                                "local_tail_sw2_5pct": float(t5_p[qi]),
                                "local_tail_sw2_1pct": float(t1_p[qi]),
                            }
                        )

    return pd.DataFrame(bank_rows), pd.DataFrame(per_query_rows)
