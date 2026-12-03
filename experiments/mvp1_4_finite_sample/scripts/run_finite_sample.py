"""Phase 1-3: Finite-Sample Score Estimation Experiment across A/B/C/D x 10 seeds x n in {1..256}.

Strictly enforces:
  - Reuses exact MVP-1.1/1.2/1.3 data splits & MVP-1.2 Analytic Posterior Oracle (zero modification).
  - Strict context-ID disjoint splits: train (200 pairs) / val (200 pairs) / test_random (300 pairs)
    plus auxiliary test_stratified (200 pairs, evaluation only, never used for calibration/weights).
  - Nested sampling: Y_i^(n) = {Y_i^(1), ..., Y_i^(n)} from a single n_max=256 draw per replicate.
  - All 4 scores (ES, VS, QS, TWCRPS) use the EXACT SAME future trajectory samples per replicate.
  - Also runs an Independent RNG Stream sensitivity check (Section 10) where each score draws
    independent samples from (P_i, P_j) to measure Common Random Numbers (CRN) coupling.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_4_finite_sample/scripts/run_finite_sample.py --part all
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_3_structure_scoring.scripts.run_score_diagnostics import (
    load_cached_engine,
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
from experiments.mvp1_3_structure_scoring.src.utils.reproducibility import load_mvp1_3_configs
from experiments.mvp1_4_finite_sample.src.analysis.bias_variance import (
    compute_bias_variance_metrics,
)
from experiments.mvp1_4_finite_sample.src.analysis.confidence_intervals import (
    hierarchical_bootstrap_ci,
    holm_bonferroni_adjust,
    paired_permutation_test,
    summarize_array_with_ci,
)
from experiments.mvp1_4_finite_sample.src.analysis.ranking_stability import (
    compute_ranking_stability_metrics,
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
    PairOracleDataset,
    build_disjoint_random_pairs,
    build_oracle_stratified_pairs,
    compute_pair_oracle_references,
    draw_nested_replicate,
)
from experiments.mvp1_4_finite_sample.src.sampling.posterior_sampler import (
    PosteriorMixtureSampler,
)
from experiments.mvp1_4_finite_sample.src.utils.hashing import run_git_cmd
from experiments.mvp1_4_finite_sample.src.utils.reproducibility import (
    ensure_mvp1_4_dirs,
    load_mvp1_4_configs,
    resolve_device,
    setup_logger,
)

SCORES = ("es", "vs", "qs", "tw")


def run_replicates_for_split(
    sampler: PosteriorMixtureSampler,
    pair_ds: PairOracleDataset,
    engine,
    sample_sizes: Sequence[int],
    n_replicates: int,
    base_seed: int,
    score_est_cfg: Dict[str, Any],
    collect_breakdowns: bool = False,
) -> Dict[str, Any]:
    """Run n_replicates nested Monte Carlo replicates sharing identical draws across ES, VS, QS, TWCRPS."""
    sizes = [int(s) for s in sample_sizes]
    n_s = len(sizes)
    n_p = len(pair_ds.pair_i)
    n_r = int(n_replicates)

    # Primary array: (4, n_sizes, P, R) in float64
    est_4npr = np.empty((4, n_s, n_p, n_r), dtype=np.float64)
    es_vstat_npr = np.empty((n_s, n_p, n_r), dtype=np.float64) if collect_breakdowns else None
    vs_vstat_npr = np.empty((n_s, n_p, n_r), dtype=np.float64) if collect_breakdowns else None
    vs_cross_npr = np.empty((n_s, n_p, n_r), dtype=np.float64) if collect_breakdowns else None
    lag_names = sorted(engine.vs_pairs.group_masks.keys())
    vs_lags_gnpr = (
        {g: np.empty((n_s, n_p, n_r), dtype=np.float64) for g in lag_names}
        if collect_breakdowns
        else None
    )

    qs_cfg = score_est_cfg["quantile_score"]
    tw_cfg = score_est_cfg["tail_crps"]
    es_cfg = score_est_cfg["energy_score"]
    vs_cfg = score_est_cfg["variogram_score"]
    folds_by_n = qs_cfg["cross_fitting"]["folds_by_n"]
    qs_prim = [float(x) for x in qs_cfg["primary_levels"]]
    qs_ext = [float(x) for x in qs_cfg["extreme_levels"]]
    all_qs_taus = sorted(set(qs_prim + qs_ext))
    kappa_aux = [float(x) for x in tw_cfg["kappa_auxiliary"]]
    all_kappas = sorted(set([float(tw_cfg["kappa_primary"])] + kappa_aux))

    qs_tau_tnpr = (
        {t: np.empty((n_s, n_p, n_r), dtype=np.float64) for t in all_qs_taus}
        if collect_breakdowns
        else None
    )
    tw_lower_npr = np.empty((n_s, n_p, n_r), dtype=np.float64) if collect_breakdowns else None
    tw_body_npr = np.empty((n_s, n_p, n_r), dtype=np.float64) if collect_breakdowns else None
    tw_upper_npr = np.empty((n_s, n_p, n_r), dtype=np.float64) if collect_breakdowns else None
    tw_kap_knpr = (
        {k: np.empty((n_s, n_p, n_r), dtype=np.float64) for k in all_kappas}
        if collect_breakdowns
        else None
    )

    es_batch = int(es_cfg.get("batch_pairs", 100))
    for r in range(n_r):
        batch = draw_nested_replicate(
            sampler=sampler,
            q_i=pair_ds.q_i,
            q_j=pair_ds.q_j,
            sample_sizes=sizes,
            replicate_idx=r,
            base_seed=base_seed,
        )
        es_out = estimate_energy_nested_batch(
            batch.y_p, batch.y_q, sizes, beta=float(es_cfg["beta"]), batch_pairs=es_batch
        )
        vs_out = estimate_variogram_nested_batch(
            batch.y_p,
            batch.y_q,
            sizes,
            pair_spec_primary=engine.vs_pairs,
            pair_spec_with_cross=engine.vs_pairs_with_cross if collect_breakdowns else None,
            p=float(vs_cfg["p"]),
            batch_pairs=es_batch,
            report_per_lag=collect_breakdowns,
        )
        qs_out, tw_out = estimate_qs_and_twcrps_joint_nested_batch(
            batch.y_p,
            batch.y_q,
            sizes,
            quad=engine.tw_quad,
            qs_primary_levels=qs_prim,
            qs_extreme_levels=qs_ext,
            extreme_min_fit_samples=int(qs_cfg["extreme_min_fit_samples"]),
            kappa_aux=kappa_aux,
            folds_by_n=folds_by_n,
            batch_pairs=150,
        )
        for ni, n in enumerate(sizes):
            est_4npr[0, ni, :, r] = es_out.u_stat_by_n[n]
            est_4npr[1, ni, :, r] = vs_out.u_stat_by_n[n]
            est_4npr[2, ni, :, r] = qs_out.qs_primary_by_n[n]
            est_4npr[3, ni, :, r] = tw_out.tw_total_by_n[n]
            if collect_breakdowns:
                es_vstat_npr[ni, :, r] = es_out.v_stat_by_n[n]
                vs_vstat_npr[ni, :, r] = vs_out.v_stat_by_n[n]
                if vs_out.cross_var_by_n is not None:
                    vs_cross_npr[ni, :, r] = vs_out.cross_var_by_n[n]
                for g in lag_names:
                    vs_lags_gnpr[g][ni, :, r] = vs_out.per_lag_by_n[n][g]
                for t in all_qs_taus:
                    qs_tau_tnpr[t][ni, :, r] = qs_out.per_tau_by_n[n][t]
                tw_lower_npr[ni, :, r] = tw_out.tw_lower_by_n[n]
                tw_body_npr[ni, :, r] = tw_out.tw_body_by_n[n]
                tw_upper_npr[ni, :, r] = tw_out.tw_upper_by_n[n]
                for k in all_kappas:
                    tw_kap_knpr[k][ni, :, r] = tw_out.tw_kappa_by_n[n][k]

    out: Dict[str, Any] = {
        "est_4npr": est_4npr,
        "sample_sizes": np.asarray(sizes, dtype=np.int64),
        "oracle_4p": np.stack([pair_ds.oracle_es, pair_ds.oracle_vs, pair_ds.oracle_qs, pair_ds.oracle_tw], axis=0),
        "oracle_sw2_p": pair_ds.oracle_sw2,
        "pair_i": pair_ds.pair_i,
        "pair_j": pair_ds.pair_j,
    }
    if collect_breakdowns:
        out.update(
            {
                "es_vstat_npr": es_vstat_npr,
                "vs_vstat_npr": vs_vstat_npr,
                "vs_cross_npr": vs_cross_npr,
                "oracle_vs_cross_p": pair_ds.oracle_vs_cross,
                "vs_lags_gnpr": vs_lags_gnpr,
                "oracle_vs_lags": pair_ds.oracle_vs_per_lag,
                "qs_tau_tnpr": qs_tau_tnpr,
                "oracle_qs_taus": pair_ds.oracle_qs_per_tau,
                "tw_lower_npr": tw_lower_npr,
                "tw_body_npr": tw_body_npr,
                "tw_upper_npr": tw_upper_npr,
                "oracle_tw_lower_p": pair_ds.oracle_tw_lower,
                "oracle_tw_body_p": pair_ds.oracle_tw_body,
                "oracle_tw_upper_p": pair_ds.oracle_tw_upper,
                "tw_kap_knpr": tw_kap_knpr,
            }
        )
    return out


def run_independent_rng_stream_check(
    sampler: PosteriorMixtureSampler,
    pair_ds: PairOracleDataset,
    engine,
    sample_sizes: Sequence[int],
    n_replicates: int,
    base_seed: int,
    score_est_cfg: Dict[str, Any],
) -> np.ndarray:
    """Section 10 sensitivity check: each of the 4 scores draws independent future samples."""
    sizes = [int(s) for s in sample_sizes]
    n_s = len(sizes)
    n_p = len(pair_ds.pair_i)
    n_r = int(n_replicates)
    est_4npr = np.empty((4, n_s, n_p, n_r), dtype=np.float64)

    qs_cfg = score_est_cfg["quantile_score"]
    tw_cfg = score_est_cfg["tail_crps"]
    es_cfg = score_est_cfg["energy_score"]
    vs_cfg = score_est_cfg["variogram_score"]
    folds_by_n = qs_cfg["cross_fitting"]["folds_by_n"]
    qs_prim = [float(x) for x in qs_cfg["primary_levels"]]

    for r in range(n_r):
        # 4 strictly disjoint RNG streams (offset by 1_000_000 per score)
        b_es = draw_nested_replicate(sampler, pair_ds.q_i, pair_ds.q_j, sizes, r, base_seed + 100000)
        b_vs = draw_nested_replicate(sampler, pair_ds.q_i, pair_ds.q_j, sizes, r, base_seed + 200000)
        b_qs = draw_nested_replicate(sampler, pair_ds.q_i, pair_ds.q_j, sizes, r, base_seed + 300000)
        b_tw = draw_nested_replicate(sampler, pair_ds.q_i, pair_ds.q_j, sizes, r, base_seed + 400000)

        es_out = estimate_energy_nested_batch(b_es.y_p, b_es.y_q, sizes, beta=float(es_cfg["beta"]))
        vs_out = estimate_variogram_nested_batch(b_vs.y_p, b_vs.y_q, sizes, engine.vs_pairs, p=float(vs_cfg["p"]), report_per_lag=False)
        qs_out, _ = estimate_qs_and_twcrps_joint_nested_batch(
            b_qs.y_p, b_qs.y_q, sizes, quad=engine.tw_quad, qs_primary_levels=qs_prim,
            qs_extreme_levels=[], kappa_aux=[], folds_by_n=folds_by_n,
        )
        _, tw_out = estimate_qs_and_twcrps_joint_nested_batch(
            b_tw.y_p, b_tw.y_q, sizes, quad=engine.tw_quad, qs_primary_levels=qs_prim,
            qs_extreme_levels=[], kappa_aux=[], folds_by_n=folds_by_n,
        )
        for ni, n in enumerate(sizes):
            est_4npr[0, ni, :, r] = es_out.u_stat_by_n[n]
            est_4npr[1, ni, :, r] = vs_out.u_stat_by_n[n]
            est_4npr[2, ni, :, r] = qs_out.qs_primary_by_n[n]
            est_4npr[3, ni, :, r] = tw_out.tw_total_by_n[n]
    return est_4npr


def run_scenario_finite_sample(
    sc: str,
    seeds: List[int],
    cfgs: Dict[str, Any],
    mvp1_3_cfgs: Dict[str, Any],
    mvp1_1_cfg: Dict[str, Any],
    mod_root: Path,
    device: torch.device,
    logger,
    force: bool = False,
) -> None:
    samp_cfg = cfgs["sampling"]["sampling"]
    est_cfg = cfgs["score_estimation"]["score_estimation"]
    audit_cfg = cfgs["audit"]["audit"]
    score_cfg = mvp1_3_cfgs["scoring"]["scoring"]
    orc_cfg = mvp1_3_cfgs["oracle"]["oracle"]

    oracle_dir = REPO_ROOT / audit_cfg["mvp1_3_outputs"] / "oracle"
    samples_dir = mod_root / "outputs" / "samples"
    fs_seed_dir = mod_root / "outputs" / "finite_sample" / "seeds"
    samples_dir.mkdir(parents=True, exist_ok=True)
    fs_seed_dir.mkdir(parents=True, exist_ok=True)

    sample_sizes = [int(x) for x in samp_cfg["sample_sizes"]]
    indep_sizes = [int(x) for x in samp_cfg["independent_rng_sample_sizes"]]
    M_orc = int(samp_cfg["oracle_sw2_M"])
    L_orc = int(samp_cfg["oracle_sw2_L"])
    rrmse_eps = float(est_cfg["rrmse_eps"])
    zero_thresh = float(est_cfg["zero_oracle_threshold"])
    qs_prim = [float(x) for x in est_cfg["quantile_score"]["primary_levels"]]
    qs_ext = [float(x) for x in est_cfg["quantile_score"]["extreme_levels"]]
    ext_min_fit = int(est_cfg["quantile_score"]["extreme_min_fit_samples"])
    top_ks = [int(x) for x in cfgs["fusion"]["fusion"]["top_k_list"]]

    hm = build_calibrated_history_model(mvp1_1_cfg["data"])
    post_model = AnalyticPosteriorModel(hm)
    gen = create_mvp1_3_generator(sc, mvp1_1_cfg["data"], hm)
    engine = load_cached_engine(gen, score_cfg, oracle_dir, device)
    sampler = PosteriorMixtureSampler(gen, device=device)

    for seed in seeds:
        done_file = fs_seed_dir / f"{sc}_seed{seed}_DONE.json"
        if done_file.exists() and not force:
            logger.info("[SKIP] %s | seed=%d already completed", sc, seed)
            continue

        t0 = time.perf_counter()
        splits = generate_mvp1_1_splits(gen, mvp1_1_cfg["data"], seed=seed)
        tr_sp = splits["metric_train"]
        va_sp = splits["validation"]
        te_sp = splits["test"]

        q_tr = post_model.posterior_prob(tr_sp.histories)
        q_va = post_model.posterior_prob(va_sp.histories)
        q_te = post_model.posterior_prob(te_sp.histories)

        # Analytic Posterior Oracle SW2 within each strictly disjoint split
        oracle = AnalyticSlicedWassersteinOracle(
            generator=gen,
            max_projections=M_orc,
            projection_seed=int(orc_cfg["random_seed"]),
            bisection_iterations=int(orc_cfg["bisection_iterations"]),
            cdf_tolerance=float(orc_cfg["cdf_tolerance"]),
            chunk_size=int(orc_cfg.get("chunk_size", 128)),
        )
        sw2_tr = oracle.distance_matrix(tr_sp.histories, tr_sp.histories, M=M_orc, L=L_orc, key1="tr", key2="tr")
        sw2_va = oracle.distance_matrix(va_sp.histories, va_sp.histories, M=M_orc, L=L_orc, key1="va", key2="va")
        sw2_te = oracle.distance_matrix(te_sp.histories, te_sp.histories, M=M_orc, L=L_orc, key1="te", key2="te")

        p_seed = int(seed) + int(samp_cfg["pair_seed_offset"])
        tr_i, tr_j = build_disjoint_random_pairs(len(tr_sp), int(samp_cfg["n_pairs_train"]), seed=p_seed + 1)
        va_i, va_j = build_disjoint_random_pairs(len(va_sp), int(samp_cfg["n_pairs_val"]), seed=p_seed + 2)
        te_i, te_j = build_disjoint_random_pairs(len(te_sp), int(samp_cfg["n_pairs_test_random"]), seed=p_seed + 3)
        st_i, st_j = build_oracle_stratified_pairs(
            sw2_te,
            n_pairs=int(samp_cfg["n_pairs_test_stratified"]),
            n_quantiles=int(samp_cfg["stratified_quantiles"]),
            seed=p_seed + 4,
        )

        # Compute exact Oracle references per split
        ds_tr = compute_pair_oracle_references("train", sc, seed, tr_i, tr_j, q_tr, sw2_tr, engine, qs_prim, qs_ext)
        ds_va = compute_pair_oracle_references("val", sc, seed, va_i, va_j, q_va, sw2_va, engine, qs_prim, qs_ext)
        ds_te = compute_pair_oracle_references("test_random", sc, seed, te_i, te_j, q_te, sw2_te, engine, qs_prim, qs_ext)
        ds_st = compute_pair_oracle_references("test_stratified", sc, seed, st_i, st_j, q_te, sw2_te, engine, qs_prim, qs_ext)

        # Strictly verify ZERO context-ID overlap across train / val / test
        tr_ids = set(ds_tr.context_ids_i + ds_tr.context_ids_j)
        va_ids = set(ds_va.context_ids_i + ds_va.context_ids_j)
        te_ids = set(ds_te.context_ids_i + ds_te.context_ids_j)
        assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)

        s_seed = int(seed) + int(samp_cfg["sample_seed_offset"])
        res_tr = run_replicates_for_split(
            sampler, ds_tr, engine, sample_sizes, int(samp_cfg["replicates_train"]), s_seed + 10000, est_cfg, collect_breakdowns=False
        )
        res_va = run_replicates_for_split(
            sampler, ds_va, engine, sample_sizes, int(samp_cfg["replicates_val"]), s_seed + 20000, est_cfg, collect_breakdowns=False
        )
        res_te = run_replicates_for_split(
            sampler, ds_te, engine, sample_sizes, int(samp_cfg["replicates_test"]), s_seed + 30000, est_cfg, collect_breakdowns=True
        )
        res_st = run_replicates_for_split(
            sampler, ds_st, engine, sample_sizes, int(samp_cfg["replicates_aux_stratified"]), s_seed + 40000, est_cfg, collect_breakdowns=False
        )

        # Independent RNG stream sensitivity check on test_random (Section 10)
        indep_seed = int(seed) + int(samp_cfg["indep_stream_seed_offset"])
        est_indep = run_independent_rng_stream_check(
            sampler, ds_te, engine, indep_sizes, int(samp_cfg["replicates_independent_rng"]), indep_seed, est_cfg
        )

        # Persist compact NPZ replicate archive for Phases 2 & 3 (error covariance & adaptive fusion)
        np.savez_compressed(
            samples_dir / f"{sc}_seed{seed}_replicates.npz",
            sample_sizes=np.asarray(sample_sizes, dtype=np.int64),
            indep_sizes=np.asarray(indep_sizes, dtype=np.int64),
            train_est=res_tr["est_4npr"],
            train_oracle=res_tr["oracle_4p"],
            train_sw2=res_tr["oracle_sw2_p"],
            train_pair_i=res_tr["pair_i"],
            train_pair_j=res_tr["pair_j"],
            val_est=res_va["est_4npr"],
            val_oracle=res_va["oracle_4p"],
            val_sw2=res_va["oracle_sw2_p"],
            val_pair_i=res_va["pair_i"],
            val_pair_j=res_va["pair_j"],
            test_est=res_te["est_4npr"],
            test_oracle=res_te["oracle_4p"],
            test_sw2=res_te["oracle_sw2_p"],
            test_pair_i=res_te["pair_i"],
            test_pair_j=res_te["pair_j"],
            test_strat_est=res_st["est_4npr"],
            test_strat_oracle=res_st["oracle_4p"],
            test_strat_sw2=res_st["oracle_sw2_p"],
            test_strat_pair_i=res_st["pair_i"],
            test_strat_pair_j=res_st["pair_j"],
            test_indep_est=est_indep,
        )

        # Compute per-seed Finite-Sample Bias/Variance/RMSE/RRMSE & Ranking Stability tables
        main_rows: List[Dict[str, Any]] = []
        for split_label, res_obj in [("test_random", res_te), ("test_stratified", res_st)]:
            est_4npr = res_obj["est_4npr"]
            orc_4p = res_obj["oracle_4p"]
            sw2_p = res_obj["oracle_sw2_p"]
            for s_idx, s_name in enumerate(SCORES):
                for ni, n in enumerate(sample_sizes):
                    est_pr = est_4npr[s_idx, ni]
                    bv = compute_bias_variance_metrics(
                        est_pr, orc_4p[s_idx], rrmse_eps=rrmse_eps, zero_oracle_threshold=zero_thresh
                    )
                    rk_self = compute_ranking_stability_metrics(est_pr, orc_4p[s_idx], top_ks=top_ks)
                    rk_sw2 = compute_ranking_stability_metrics(est_pr, sw2_p, top_ks=top_ks)
                    is_unb = bool(n >= 2)
                    est_kind = (
                        ("u_statistic_unbiased" if s_name == "es" else "unbiased_var_corrected" if s_name == "vs" else "kfold_cross_fitted")
                        if is_unb
                        else ("v_statistic_biased" if s_name in ("es", "vs") else "naive_plugin_n1_biased")
                    )
                    row = {
                        "scenario": sc,
                        "seed": seed,
                        "eval_split": split_label,
                        "score": s_name,
                        "n": int(n),
                        "is_unbiased_or_cf": is_unb,
                        "estimator_type": est_kind,
                        **bv,
                        **{f"self_{k}": v for k, v in rk_self.items()},
                        **{f"sw2_{k}": v for k, v in rk_sw2.items()},
                    }
                    main_rows.append(row)

        pd.DataFrame(main_rows).to_csv(fs_seed_dir / f"{sc}_seed{seed}_main_metrics.csv", index=False)

        # Detailed breakdowns on test_random: V-stat vs U-stat, VS per-lag & cross-var, QS per-tau, TW regions & kappa
        aux_rows: List[Dict[str, Any]] = []
        for ni, n in enumerate(sample_sizes):
            # ES V-stat benchmark
            bv_ev = compute_bias_variance_metrics(res_te["es_vstat_npr"][ni], res_te["oracle_4p"][0], rrmse_eps, zero_thresh)
            aux_rows.append({"scenario": sc, "seed": seed, "group": "es_vstat_biased", "n": n, **bv_ev})
            # VS V-stat & cross-var
            bv_vv = compute_bias_variance_metrics(res_te["vs_vstat_npr"][ni], res_te["oracle_4p"][1], rrmse_eps, zero_thresh)
            aux_rows.append({"scenario": sc, "seed": seed, "group": "vs_vstat_biased", "n": n, **bv_vv})
            bv_vc = compute_bias_variance_metrics(res_te["vs_cross_npr"][ni], res_te["oracle_vs_cross_p"], rrmse_eps, zero_thresh)
            aux_rows.append({"scenario": sc, "seed": seed, "group": "vs_with_cross_var", "n": n, **bv_vc})
            for gname, g_arr in res_te["vs_lags_gnpr"].items():
                bv_lg = compute_bias_variance_metrics(g_arr[ni], res_te["oracle_vs_lags"][gname], rrmse_eps, zero_thresh)
                aux_rows.append({"scenario": sc, "seed": seed, "group": f"vs_{gname}", "n": n, **bv_lg})
            # QS per-tau (including extreme 0.01 / 0.99 with explicit reliability flag)
            n_fit_min = 1 if n < 2 else (n - n // (2 if n <= 4 else 4 if n == 8 else 8))
            for tv, t_arr in res_te["qs_tau_tnpr"].items():
                bv_t = compute_bias_variance_metrics(t_arr[ni], res_te["oracle_qs_taus"][tv], rrmse_eps, zero_thresh)
                rel = True if (tv not in (0.01, 0.99)) else bool(n >= 2 and n_fit_min >= ext_min_fit)
                aux_rows.append(
                    {
                        "scenario": sc,
                        "seed": seed,
                        "group": f"qs_tau_{tv:.2f}",
                        "n": n,
                        "extreme_reliable": rel,
                        "fit_size_min": n_fit_min,
                        **bv_t,
                    }
                )
            # TWCRPS regional decomposition (lower / body / upper) and kappa sensitivity
            for rname, arr_r, orc_r in [
                ("tw_lower", res_te["tw_lower_npr"][ni], res_te["oracle_tw_lower_p"]),
                ("tw_body", res_te["tw_body_npr"][ni], res_te["oracle_tw_body_p"]),
                ("tw_upper", res_te["tw_upper_npr"][ni], res_te["oracle_tw_upper_p"]),
            ]:
                bv_r = compute_bias_variance_metrics(arr_r, orc_r, rrmse_eps, zero_thresh)
                aux_rows.append({"scenario": sc, "seed": seed, "group": rname, "n": n, **bv_r})
            for kv, k_arr in res_te["tw_kap_knpr"].items():
                orc_k = res_te["oracle_tw_body_p"] + ((1.0 + kv) / 5.0) * (
                    res_te["oracle_tw_lower_p"] + res_te["oracle_tw_upper_p"]
                )
                bv_k = compute_bias_variance_metrics(k_arr[ni], orc_k, rrmse_eps, zero_thresh)
                aux_rows.append({"scenario": sc, "seed": seed, "group": f"tw_kappa_{kv:.0f}", "n": n, **bv_k})

        pd.DataFrame(aux_rows).to_csv(fs_seed_dir / f"{sc}_seed{seed}_aux_breakdowns.csv", index=False)

        elapsed = time.perf_counter() - t0
        with open(done_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "scenario": sc,
                    "seed": seed,
                    "elapsed_sec": round(elapsed, 2),
                    "oracle_numerical_errors": ds_te.oracle_numerical_errors,
                    "n_pairs_train": len(tr_i),
                    "n_pairs_val": len(va_i),
                    "n_pairs_test_random": len(te_i),
                    "n_pairs_test_stratified": len(st_i),
                    "replicates_test": int(samp_cfg["replicates_test"]),
                },
                f,
                indent=2,
            )
        logger.info("[PHASE1 DONE] %s | seed=%d | %.1fs | max_qmc_se=%.2e", sc, seed, elapsed, ds_te.oracle_numerical_errors["es_max_qmc_se"])


def aggregate_finite_sample(cfgs: Dict[str, Any], mod_root: Path, logger) -> None:
    """Aggregate all per-seed CSVs into 10-seed summary tables + paired tests + hierarchical bootstrap."""
    fs_dir = mod_root / "outputs" / "finite_sample"
    seed_dir = fs_dir / "seeds"
    samples_dir = mod_root / "outputs" / "samples"
    stat_dir = mod_root / "outputs" / "statistics"
    stat_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = cfgs["evaluation"]["evaluation"]
    samp_cfg = cfgs["sampling"]["sampling"]

    main_files = sorted(seed_dir.glob("*_main_metrics.csv"))
    aux_files = sorted(seed_dir.glob("*_aux_breakdowns.csv"))
    done_files = sorted(seed_dir.glob("*_DONE.json"))
    if not main_files:
        raise RuntimeError("No finite_sample per-seed files found to aggregate.")

    main_df = pd.concat([pd.read_csv(f) for f in main_files], ignore_index=True)
    aux_df = pd.concat([pd.read_csv(f) for f in aux_files], ignore_index=True)
    main_df.to_csv(fs_dir / "finite_sample_per_seed.csv", index=False)
    aux_df.to_csv(fs_dir / "finite_sample_aux_per_seed.csv", index=False)

    # Aggregate 10-seed summary with bootstrap 95% CIs
    metrics_agg = [
        "bias_mean", "abs_bias_mean", "var_mean", "std_mean", "rmse_global",
        "rrmse_global", "rrmse_pair_median_nz", "zero_oracle_mae", "neg_fraction",
        "self_spearman_mean", "self_kendall_mean", "self_pairwise_acc_mean",
        "self_recall_at_10_mean", "self_recall_at_30_mean", "self_recall_at_50_mean",
        "self_replicate_rank_consistency",
        "sw2_spearman_mean", "sw2_kendall_mean", "sw2_pairwise_acc_mean",
        "sw2_recall_at_10_mean", "sw2_recall_at_30_mean", "sw2_recall_at_50_mean",
    ]
    n_boot = int(eval_cfg["bootstrap_resamples"])
    b_seed = int(eval_cfg["bootstrap_seed"])

    sum_rows: List[Dict[str, Any]] = []
    for (sc, sp, score, n), grp in main_df.groupby(["scenario", "eval_split", "score", "n"], sort=True):
        row: Dict[str, Any] = {
            "scenario": sc,
            "eval_split": sp,
            "score": score,
            "n": int(n),
            "n_seeds": int(len(grp)),
            "is_unbiased_or_cf": bool(grp["is_unbiased_or_cf"].iloc[0]),
            "estimator_type": str(grp["estimator_type"].iloc[0]),
            "oracle_mean": float(grp["oracle_mean"].mean()),
        }
        for col in metrics_agg:
            st = summarize_array_with_ci(grp[col].values, n_resamples=n_boot, seed=b_seed)
            row[f"{col}_mean"] = st["mean"]
            row[f"{col}_std"] = st["std"]
            row[f"{col}_median"] = st["median"]
            row[f"{col}_ci95_low"] = st["ci95_low"]
            row[f"{col}_ci95_high"] = st["ci95_high"]
        sum_rows.append(row)
    pd.DataFrame(sum_rows).to_csv(fs_dir / "finite_sample_summary.csv", index=False)

    # Aggregate auxiliary breakdowns
    aux_summary = (
        aux_df.groupby(["scenario", "group", "n"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            oracle_mean=("oracle_mean", "mean"),
            bias_mean=("bias_mean", "mean"),
            var_mean=("var_mean", "mean"),
            rmse_global=("rmse_global", "mean"),
            rrmse_global=("rrmse_global", "mean"),
            zero_oracle_mae=("zero_oracle_mae", "mean"),
            neg_fraction=("neg_fraction", "mean"),
        )
    )
    aux_summary.to_csv(fs_dir / "finite_sample_aux_summary.csv", index=False)

    # Seed-level paired permutation tests + Holm correction between scores on test_random
    pair_rows: List[Dict[str, Any]] = []
    te_main = main_df[main_df["eval_split"] == "test_random"]
    for sc in samp_cfg["scenarios"]:
        for n in [8, 16, 32, 64, 128, 256]:
            sub = te_main[(te_main["scenario"] == sc) & (te_main["n"] == n)]
            for s1, s2 in eval_cfg["primary_score_comparisons"]:
                g1 = sub[sub["score"] == s1].sort_values("seed")
                g2 = sub[sub["score"] == s2].sort_values("seed")
                for met in ("rrmse_global", "sw2_spearman_mean", "self_spearman_mean", "sw2_pairwise_acc_mean"):
                    v1 = g1[met].values
                    v2 = g2[met].values
                    if np.any(~np.isfinite(v1)) or np.any(~np.isfinite(v2)):
                        continue
                    diff = v1 - v2
                    lo, hi = summarize_array_with_ci(diff, n_resamples=n_boot, seed=b_seed)["ci95_low"], summarize_array_with_ci(diff, n_resamples=n_boot, seed=b_seed)["ci95_high"]
                    pval = paired_permutation_test(v1, v2, seed=b_seed)
                    pair_rows.append(
                        {
                            "scenario": sc,
                            "n": int(n),
                            "score_a": s1,
                            "score_b": s2,
                            "metric": met,
                            "mean_a": float(np.mean(v1)),
                            "mean_b": float(np.mean(v2)),
                            "diff_a_minus_b": float(np.mean(diff)),
                            "diff_ci95_low": float(lo),
                            "diff_ci95_high": float(hi),
                            "p_raw": pval,
                        }
                    )
    pt_df = pd.DataFrame(pair_rows)
    pt_df["p_holm"] = np.nan
    for (sc, n, met), grp in pt_df.groupby(["scenario", "n", "metric"]):
        pt_df.loc[grp.index, "p_holm"] = holm_bonferroni_adjust(grp["p_raw"].values)
    pt_df["significant_holm_005"] = pt_df["p_holm"] < 0.05
    pt_df.to_csv(stat_dir / "score_paired_tests.csv", index=False)

    # 3-level Hierarchical Bootstrap (Seeds -> Pairs -> MC Replicates) on test_random absolute error
    hier_rows: List[Dict[str, Any]] = []
    n_hboot = int(eval_cfg["hierarchical_bootstrap_resamples"])
    seeds_all = [int(s) for s in samp_cfg["seeds"]]
    for sc in samp_cfg["scenarios"]:
        loaded = [np.load(samples_dir / f"{sc}_seed{s}_replicates.npz") for s in seeds_all]
        sz_arr = loaded[0]["sample_sizes"].tolist()
        for n in [8, 32, 128, 256]:
            ni = sz_arr.index(n)
            for si, sname in enumerate(SCORES):
                # Build (S=10, P=300, R=100) squared-error and raw-error tensors
                err_spr = np.stack(
                    [ld["test_est"][si, ni] - ld["test_oracle"][si][:, None] for ld in loaded], axis=0
                )
                abs_err_spr = np.abs(err_spr)
                hb_bias = hierarchical_bootstrap_ci(err_spr, n_resamples=n_hboot, seed=b_seed + ni * 17 + si)
                hb_mae = hierarchical_bootstrap_ci(abs_err_spr, n_resamples=n_hboot, seed=b_seed + ni * 31 + si)
                hier_rows.append(
                    {
                        "scenario": sc,
                        "score": sname,
                        "n": int(n),
                        "bias_mean": hb_bias["mean"],
                        "bias_hier_ci95_low": hb_bias["hier_ci95_low"],
                        "bias_hier_ci95_high": hb_bias["hier_ci95_high"],
                        "mae_mean": hb_mae["mean"],
                        "mae_hier_ci95_low": hb_mae["hier_ci95_low"],
                        "mae_hier_ci95_high": hb_mae["hier_ci95_high"],
                    }
                )
    pd.DataFrame(hier_rows).to_csv(stat_dir / "hierarchical_bootstrap_summary.csv", index=False)

    # Collect Oracle numerical error logs
    orc_err_rows = []
    for dfp in done_files:
        d = json.loads(dfp.read_text(encoding="utf-8"))
        orc_err_rows.append({"scenario": d["scenario"], "seed": d["seed"], **d["oracle_numerical_errors"]})
    pd.DataFrame(orc_err_rows).to_csv(fs_dir / "oracle_numerical_errors.csv", index=False)

    manifest = {
        "stage": "Phase 1-3 Finite-Sample Estimation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": run_git_cmd(REPO_ROOT, ["rev-parse", "HEAD"]),
        "n_seed_files": len(main_files),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
    }
    with open(mod_root / "outputs" / "logs" / "finite_sample_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info("[PHASE1 AGG DONE] main_files=%d | paired_tests=%d | hier_boot=%d", len(main_files), len(pt_df), len(hier_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="DCLF-MVP-1.4 Phase 1-3 Finite-Sample Score Estimation")
    parser.add_argument("--part", choices=["all", "run", "aggregate"], default="all")
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    mod_root = REPO_ROOT / "experiments" / "mvp1_4_finite_sample"
    ensure_mvp1_4_dirs(mod_root)
    cfgs = load_mvp1_4_configs(mod_root / "config")
    audit_cfg = cfgs["audit"]["audit"]
    samp_cfg = cfgs["sampling"]["sampling"]

    mvp1_3_cfgs = load_mvp1_3_configs(REPO_ROOT / audit_cfg["mvp1_3_config_dir"])
    with open(REPO_ROOT / audit_cfg["mvp1_1_config"], "r", encoding="utf-8") as f:
        mvp1_1_cfg = yaml.safe_load(f)

    sc_tag = "_".join(args.scenarios) if args.scenarios else "all"
    logger = setup_logger(f"mvp1_4_fs_{sc_tag}", mod_root / "outputs" / "logs" / f"finite_sample_{sc_tag}.log")
    device = resolve_device(prefer_gpu=True)

    scenarios = args.scenarios if args.scenarios else list(samp_cfg["scenarios"])
    seeds = args.seeds if args.seeds else [int(s) for s in samp_cfg["seeds"]]

    if args.part in ("all", "run"):
        logger.info("Phase 1 Run | Device=%s | Scenarios=%s | Seeds=%s", device, scenarios, seeds)
        for sc in scenarios:
            run_scenario_finite_sample(sc, seeds, cfgs, mvp1_3_cfgs, mvp1_1_cfg, mod_root, device, logger, force=args.force)

    if args.part in ("all", "aggregate"):
        aggregate_finite_sample(cfgs, mod_root, logger)


if __name__ == "__main__":
    main()
