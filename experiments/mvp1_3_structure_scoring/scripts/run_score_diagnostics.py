"""Phase 2B (GATE): Oracle-level Scoring Rule Sensitivity, Complementarity & Geometry Diagnostics.

Evaluates ES, VS, QS, TWCRPS, ES+VS, ES+TW, and FCDM (ES+VS+TW) directly on exact posterior
distributions across Scenarios A, B, C, D (plus auxiliary E) over 10 seeds (2036-2045) BEFORE
training any metric learning model.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_3_structure_scoring/scripts/run_score_diagnostics.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_3_structure_scoring.src.metric.distance_geometry_audit import (
    audit_divergence_geometry,
)
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_sliced_wasserstein import (
    AnalyticSlicedWassersteinOracle,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior import AnalyticPosteriorModel
from experiments.mvp1_3_structure_scoring.src.scoring.energy_score import (
    ESComponentMatrixResult,
    energy_score_divergence_matrix,
)
from experiments.mvp1_3_structure_scoring.src.scoring.score_divergence import ScoreDivergenceEngine
from experiments.mvp1_3_structure_scoring.src.scoring.tail_weighted_crps import (
    build_twcrps_quadrature,
    twcrps_divergence_matrix,
)
from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import (
    variogram_score_divergence_matrix,
)
from experiments.mvp1_3_structure_scoring.src.utils.reproducibility import (
    load_mvp1_3_configs,
    resolve_device,
)


def compute_pairwise_ranking_accuracy(
    d_score: np.ndarray,
    d_sw2: np.ndarray,
    n_triples: int = 20000,
    seed: int = 20261355,
    tie_eps: float = 1e-12,
) -> float:
    """Fraction of sampled triples (i, j, k) with D_SW2(i,j) < D_SW2(i,k) where D_S(i,j) < D_S(i,k)."""
    rng = np.random.default_rng(int(seed))
    n_q, n_r = d_sw2.shape
    i_idx = rng.integers(0, n_q, size=n_triples)
    j_idx = rng.integers(0, n_r, size=n_triples)
    k_idx = rng.integers(0, n_r, size=n_triples)
    valid = (j_idx != k_idx) & (np.abs(d_sw2[i_idx, j_idx] - d_sw2[i_idx, k_idx]) > tie_eps)
    i_idx, j_idx, k_idx = i_idx[valid], j_idx[valid], k_idx[valid]

    sw2_less = d_sw2[i_idx, j_idx] < d_sw2[i_idx, k_idx]
    s_diff = d_score[i_idx, j_idx] - d_score[i_idx, k_idx]
    # Count strict agreement + 0.5 for exact ties
    agree_pos = np.where(sw2_less, s_diff < -tie_eps, s_diff > tie_eps)
    ties = np.abs(s_diff) <= tie_eps
    return float(np.mean(agree_pos.astype(np.float64) + 0.5 * ties.astype(np.float64)))


def compute_score_diagnostic_metrics(
    d_score: np.ndarray,
    d_sw2: np.ndarray,
    z_q: np.ndarray,
    z_r: np.ndarray,
    seed: int,
) -> Dict[str, float]:
    """Compute Section 7.4 Oracle diagnostic metrics for one score divergence matrix."""
    n_q = d_score.shape[0]
    rhos = []
    for i in range(n_q):
        if np.std(d_score[i]) < 1e-15:
            rhos.append(0.0)
        else:
            r, _ = spearmanr(d_score[i], d_sw2[i])
            rhos.append(0.0 if np.isnan(r) else float(r))
    spearman_mean = float(np.mean(rhos))

    rank_acc = compute_pairwise_ranking_accuracy(d_score, d_sw2, n_triples=15000, seed=seed)

    # Auxiliary latent-state separation diagnostics (ROC-AUC, between/within ratio, 1-NN state acc)
    diff_state = (z_q[:, None] != z_r[None, :]).astype(np.int32).ravel()
    scores_flat = d_score.ravel()
    if np.std(scores_flat) < 1e-15:
        roc_auc = 0.5
        bw_ratio = 1.0
        nn1_acc = 0.2
    else:
        roc_auc = float(roc_auc_score(diff_state, scores_flat))
        same_vals = d_score[z_q[:, None] == z_r[None, :]]
        diff_vals = d_score[z_q[:, None] != z_r[None, :]]
        bw_ratio = float(np.mean(diff_vals) / max(float(np.mean(same_vals)), 1e-15))
        nn_idx = np.argmin(d_score, axis=1)
        nn1_acc = float(np.mean(z_r[nn_idx] == z_q))

    return {
        "spearman_vs_sw2": spearman_mean,
        "pairwise_rank_acc": rank_acc,
        "state_roc_auc": roc_auc,
        "between_within_ratio": bw_ratio,
        "nn1_state_acc": nn1_acc,
    }


def load_cached_engine(
    gen,
    score_cfg: Dict[str, Any],
    oracle_dir: Path,
    device,
) -> ScoreDivergenceEngine:
    """Create ScoreDivergenceEngine loading precomputed p=18 ES QMC G-matrix if cached."""
    p_max = int(score_cfg["energy_score"]["qmc_primary_power"])
    cache_path = oracle_dir / f"{gen.scenario_name}_es_G_matrix_p{p_max}.npz"
    if cache_path.exists():
        # Construct engine with tiny dummy QMC then swap in exact cached p=18 G_matrix
        eng = ScoreDivergenceEngine(gen, score_cfg, device=device, qmc_power_levels=[10])
        npz = np.load(cache_path)
        eng.es_res = ESComponentMatrixResult(
            G_matrix=npz["G_matrix"].astype(np.float64),
            G_std_err=npz["G_std_err"].astype(np.float64),
            beta=float(npz["beta"]),
            power_level=int(npz["power_level"]),
            n_scrambles=int(npz["n_scrambles"]),
            convergence_df=pd.DataFrame(),
        )
        return eng
    return ScoreDivergenceEngine(gen, score_cfg, device=device)


def main() -> None:
    mod_root = REPO_ROOT / "experiments" / "mvp1_3_structure_scoring"
    cfgs = load_mvp1_3_configs(mod_root / "config")
    exp_cfg = cfgs["experiment"]["experiment"]
    data_cfg = cfgs["experiment"]["data"]
    orc_cfg = cfgs["oracle"]["oracle"]
    score_cfg = cfgs["scoring"]["scoring"]

    with open(REPO_ROOT / exp_cfg["mvp1_1_config"], "r", encoding="utf-8") as f:
        mvp1_1_cfg = yaml.safe_load(f)

    out_dir = REPO_ROOT / exp_cfg["output_dir"]
    oracle_dir = out_dir / "oracle"
    diag_dir = out_dir / "score_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(prefer_gpu=True)

    hm = build_calibrated_history_model(mvp1_1_cfg["data"])
    post_model = AnalyticPosteriorModel(hm)

    n_q = int(data_cfg["oracle_diag_query_size"])
    n_r = int(data_cfg["oracle_diag_ref_size"])
    M_base = int(orc_cfg["projection_count"])
    L_base = int(orc_cfg["quantile_count"])
    seeds = [int(s) for s in exp_cfg["seeds"]]
    all_scenarios = list(exp_cfg["scenarios"]) + list(exp_cfg.get("auxiliary_scenarios", []))

    per_seed_rows: List[Dict[str, Any]] = []
    lag_rows: List[Dict[str, Any]] = []
    quantile_rows: List[Dict[str, Any]] = []
    kappa_rows: List[Dict[str, Any]] = []
    geom_rows: List[Dict[str, Any]] = []
    score_corr_rows: List[Dict[str, Any]] = []

    score_names = ["es", "vs", "vs_with_cross", "qs", "tw", "tw_lower", "tw_upper", "es_vs", "es_tw", "fcdm"]

    t_all = time.perf_counter()
    for sc in all_scenarios:
        t_sc = time.perf_counter()
        is_aux = sc not in exp_cfg["scenarios"]
        # Primary A/B/C/D use full (M=256, L=1024); auxiliary non-factorable Student-t+AR(1) E uses (M=64, L=256)
        M_sc = 64 if is_aux else M_base
        L_sc = 256 if is_aux else L_base
        gen = create_mvp1_3_generator(sc, mvp1_1_cfg["data"], hm)
        engine = load_cached_engine(gen, score_cfg, oracle_dir, device)
        oracle_sw2 = AnalyticSlicedWassersteinOracle(
            generator=gen,
            max_projections=M_sc,
            projection_seed=int(orc_cfg["random_seed"]),
            bisection_iterations=int(orc_cfg["bisection_iterations"]),
            cdf_tolerance=float(orc_cfg["cdf_tolerance"]),
        )

        # Pure-state (5x5) structural diagnostics for fig05 (Scenario C lags) & fig06 (Scenario D quantiles)
        q_eye = np.eye(5, dtype=np.float64)
        if sc == "scenario_c_correlation":
            for grp_name, mask in engine.vs_pairs_with_cross.group_masks.items():
                w_sub = engine.vs_pairs_with_cross.weights[mask]
                w_sub = w_sub / np.sum(w_sub)
                d_grp, _ = variogram_score_divergence_matrix(
                    q_eye, q_eye, engine.vs_comp_moments_with_cross[:, mask], w_sub
                )
                off = d_grp[~np.eye(5, dtype=bool)]
                lag_rows.append(
                    {
                        "scenario": sc,
                        "group": grp_name,
                        "n_pairs": int(np.sum(mask)),
                        "pure_offdiag_min": float(np.min(off)),
                        "pure_offdiag_mean": float(np.mean(off)),
                        "pure_offdiag_max": float(np.max(off)),
                        "d_state0_vs_state4": float(d_grp[0, 4]),
                        "d_state2_vs_state4": float(d_grp[2, 4]),
                    }
                )
        if sc in ("scenario_d_tails", "scenario_b_variance", "scenario_a_mean"):
            base_eye = engine.compute_base_divergences(q_eye, q_eye, same_inputs=True, include_qs=True)
            for tau_val, d_tau in base_eye["qs_per_tau"].items():
                off = d_tau[~np.eye(5, dtype=bool)]
                quantile_rows.append(
                    {
                        "scenario": sc,
                        "tau": float(tau_val),
                        "pure_offdiag_min": float(np.min(off)),
                        "pure_offdiag_mean": float(np.mean(off)),
                        "pure_offdiag_max": float(np.max(off)),
                        "d_state0_vs_state4": float(d_tau[0, 4]),
                    }
                )

        # Multi-seed Oracle sensitivity evaluation (10 seeds)
        for seed_idx, seed in enumerate(seeds):
            splits = generate_mvp1_1_splits(gen, mvp1_1_cfg["data"], seed=seed)
            # Fit normalization scales strictly on training subset (zero test leakage)
            q_tr = post_model.posterior_prob(splits["metric_train"].histories[:256])
            tr_base = engine.compute_base_divergences(q_tr, q_tr, same_inputs=True, include_qs=True)
            train_scales = engine.fit_train_scales(tr_base)

            # Query (64) x Ref (128) diagnostics
            X_q = splits["test"].histories[:n_q]
            z_q = splits["test"].states[:n_q]
            X_r = splits["reference"].histories[:n_r]
            z_r = splits["reference"].states[:n_r]
            q_q = post_model.posterior_prob(X_q)
            q_r = post_model.posterior_prob(X_r)

            d_sw2 = oracle_sw2.distance_matrix(X_q, X_r, M=M_sc, L=L_sc)
            qr_base = engine.compute_base_divergences(q_q, q_r, same_inputs=False, include_qs=True)
            qr_norm = engine.build_all_normalized_and_combined(qr_base, train_scales)

            # Collect all score matrices to evaluate
            eval_mats: Dict[str, np.ndarray] = {
                "es": qr_norm["es"],
                "vs": qr_norm["vs"],
                "vs_with_cross": qr_base["vs_with_cross"],
                "qs": qr_norm["qs"],
                "tw": qr_norm["tw"],
                "tw_lower": qr_base["tw_lower"],
                "tw_upper": qr_base["tw_upper"],
                "es_vs": qr_norm["es_vs"],
                "es_tw": qr_norm["es_tw"],
                "fcdm": qr_norm["fcdm"],
            }
            for sname in score_names:
                m_dict = compute_score_diagnostic_metrics(eval_mats[sname], d_sw2, z_q, z_r, seed=seed + 100)
                per_seed_rows.append(
                    {
                        "scenario": sc,
                        "is_auxiliary_scenario": sc not in exp_cfg["scenarios"],
                        "seed": seed,
                        "score_type": sname,
                        "train_scale": train_scales.get(sname, np.nan),
                        **m_dict,
                    }
                )

            # Seed 2036 deep audits: Geometry (PSD/CND), score-to-score correlation, kappa sensitivity
            if seed_idx == 0:
                q_sq = post_model.posterior_prob(splits["test"].histories[:n_q])
                sq_base = engine.compute_base_divergences(q_sq, q_sq, same_inputs=True, include_qs=True)
                sq_norm = engine.build_all_normalized_and_combined(sq_base, train_scales)
                d_sw2_sq = oracle_sw2.distance_matrix(X_q, X_q, M=M_sc, L=L_sc)

                for gname, gmat in [
                    ("sw2_sq", d_sw2_sq ** 2),
                    ("es", sq_norm["es"]),
                    ("vs", sq_norm["vs"]),
                    ("qs", sq_norm["qs"]),
                    ("tw", sq_norm["tw"]),
                    ("es_vs", sq_norm["es_vs"]),
                    ("es_tw", sq_norm["es_tw"]),
                    ("fcdm", sq_norm["fcdm"]),
                ]:
                    ga = audit_divergence_geometry(gmat, name=gname)
                    geom_rows.append({"scenario": sc, "seed": seed, **ga})

                # Pairwise Spearman correlation between score matrices & SW2 (for fig08)
                tri = np.triu_indices(n_q, k=1)
                vecs = {
                    "SW2": d_sw2_sq[tri],
                    "ES": sq_norm["es"][tri],
                    "VS": sq_norm["vs"][tri],
                    "QS": sq_norm["qs"][tri],
                    "TWCRPS": sq_norm["tw"][tri],
                    "ES+VS": sq_norm["es_vs"][tri],
                    "ES+TW": sq_norm["es_tw"][tri],
                    "FCDM": sq_norm["fcdm"][tri],
                }
                v_keys = list(vecs.keys())
                for ka in v_keys:
                    for kb in v_keys:
                        if np.std(vecs[ka]) < 1e-15 or np.std(vecs[kb]) < 1e-15:
                            corr_val = 0.0
                        else:
                            corr_val = float(spearmanr(vecs[ka], vecs[kb])[0])
                        score_corr_rows.append({"scenario": sc, "score_a": ka, "score_b": kb, "spearman": corr_val})

                # TWCRPS kappa sensitivity (kappa in [1, 2, 4, 8]) on Validation subset (zero test leakage)
                X_val = splits["validation"].histories[:n_q]
                z_val = splits["validation"].states[:n_q]
                q_val = post_model.posterior_prob(X_val)
                d_sw2_val = oracle_sw2.distance_matrix(X_val, X_r, M=M_sc, L=L_sc)
                for kap in score_cfg["tail_crps"]["kappa_sensitivity"]:
                    quad_k = build_twcrps_quadrature(
                        tail_threshold=float(score_cfg["tail_crps"]["tail_threshold"]),
                        kappa=float(kap),
                        nodes_per_interval=int(score_cfg["tail_crps"]["quadrature_nodes_per_interval"]),
                    )
                    tw_k = twcrps_divergence_matrix(q_val, q_r, gen, quad=quad_k, marg_params=engine.marg_params)
                    mk = compute_score_diagnostic_metrics(tw_k.divergence, d_sw2_val, z_val, z_r, seed=seed + 999)
                    kappa_rows.append({"scenario": sc, "kappa": float(kap), **mk})

        print(f"[{sc}] 10-seed Oracle score diagnostics done in {time.perf_counter() - t_sc:.1f}s")

    per_seed_df = pd.DataFrame(per_seed_rows)
    summary_df = (
        per_seed_df.groupby(["scenario", "is_auxiliary_scenario", "score_type"], as_index=False)
        .agg(
            spearman_mean=("spearman_vs_sw2", "mean"),
            spearman_std=("spearman_vs_sw2", "std"),
            rank_acc_mean=("pairwise_rank_acc", "mean"),
            rank_acc_std=("pairwise_rank_acc", "std"),
            roc_auc_mean=("state_roc_auc", "mean"),
            roc_auc_std=("state_roc_auc", "std"),
            bw_ratio_mean=("between_within_ratio", "mean"),
            nn1_acc_mean=("nn1_state_acc", "mean"),
        )
    )

    per_seed_df.to_csv(diag_dir / "oracle_score_diagnostics_per_seed.csv", index=False)
    summary_df.to_csv(diag_dir / "oracle_score_diagnostics_summary.csv", index=False)
    pd.DataFrame(lag_rows).to_csv(diag_dir / "variogram_lag_analysis.csv", index=False)
    pd.DataFrame(quantile_rows).to_csv(diag_dir / "tail_quantile_analysis.csv", index=False)
    pd.DataFrame(kappa_rows).to_csv(diag_dir / "twcrps_kappa_sensitivity.csv", index=False)
    pd.DataFrame(geom_rows).to_csv(diag_dir / "geometry_audit.csv", index=False)
    pd.DataFrame(score_corr_rows).to_csv(diag_dir / "score_correlation_matrix.csv", index=False)

    print(f"\n=== PHASE 2 ORACLE DIAGNOSTICS SUMMARY ({time.perf_counter()-t_all:.1f}s total) ===")
    for sc in all_scenarios:
        print(f"\n--- {sc} ---")
        sub = summary_df[summary_df["scenario"] == sc].set_index("score_type")
        for sn in ["es", "vs", "qs", "tw", "es_vs", "es_tw", "fcdm"]:
            r = sub.loc[sn]
            print(
                f"  {sn:7s} | Spearman={r['spearman_mean']:.4f}±{r['spearman_std']:.4f} | "
                f"RankAcc={r['rank_acc_mean']:.4f} | ROC-AUC={r['roc_auc_mean']:.4f} | B/W={r['bw_ratio_mean']:.2f}x"
            )

    # Gate verification summary
    c_vs = summary_df[(summary_df["scenario"] == "scenario_c_correlation") & (summary_df["score_type"] == "vs")].iloc[0]
    d_tw = summary_df[(summary_df["scenario"] == "scenario_d_tails") & (summary_df["score_type"] == "tw")].iloc[0]
    gate = {
        "vs_identifies_c_spearman": float(c_vs["spearman_mean"]),
        "vs_identifies_c_auc": float(c_vs["roc_auc_mean"]),
        "tw_identifies_d_spearman": float(d_tw["spearman_mean"]),
        "tw_identifies_d_auc": float(d_tw["roc_auc_mean"]),
        "gate_passed": bool(c_vs["spearman_mean"] > 0.70 and d_tw["spearman_mean"] > 0.70),
    }
    with open(diag_dir / "phase2_gate_verdict.json", "w", encoding="utf-8") as f:
        json.dump(gate, f, indent=2)
    print(f"\n=== PHASE 2 GATE VERDICT: {gate} ===")


if __name__ == "__main__":
    main()
