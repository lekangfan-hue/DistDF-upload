#!/usr/bin/env python3
"""Independent Phase 5 statistical analysis (recomputed from raw CSVs) and all 12 PNG/PDF figures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.data_generators import (
    build_calibrated_history_model,
    create_scenario_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_1.src.experiment_runner import (
    aggregate_mvp1_1_raw_outputs,
    load_mvp1_1_config,
)
from experiments.mvp1_1.src.posterior_oracle import PosteriorOracle
from experiments.mvp1_1.src.statistical_tests import (
    hierarchical_bootstrap_diff_ci,
    holm_bonferroni_correction,
    mean_std_t_ci,
    paired_bootstrap_inference,
)


SCENARIO_ORDER = [
    "scenario_a_mean",
    "scenario_b_variance",
    "scenario_c_correlation",
    "scenario_d_tails",
]
SCENARIO_TITLES = {
    "scenario_a_mean": "A: Conditional Mean",
    "scenario_b_variance": "B: Conditional Variance",
    "scenario_c_correlation": "C: Temporal Correlation",
    "scenario_d_tails": "D: Non-Gaussian Tails",
}
METHOD_ORDER = [
    "euclidean",
    "stft",
    "concat_euclidean",
    "mse_metric",
    "es_metric",
    "posterior_oracle",
]
METHOD_LABELS = {
    "euclidean": "Euclidean",
    "stft": "STFT",
    "concat_euclidean": "Concat",
    "mse_metric": "MSE-Metric",
    "es_metric": "ES-Metric",
    "posterior_oracle": "Posterior Oracle",
}
METHOD_COLORS = {
    "euclidean": "#4C78A8",
    "stft": "#F58518",
    "concat_euclidean": "#54A24B",
    "mse_metric": "#B279A2",
    "es_metric": "#E45756",
    "posterior_oracle": "#2E2E2E",
}
METHOD_MARKERS = {
    "euclidean": "o",
    "stft": "s",
    "concat_euclidean": "^",
    "mse_metric": "v",
    "es_metric": "D",
    "posterior_oracle": "*",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def save_dual(fig: plt.Figure, plot_dir: Path, stem: str) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_dir / f"{stem}.png", dpi=300)
    fig.savefig(plot_dir / f"{stem}.pdf")
    plt.close(fig)


def compute_all_summaries(
    cfg: Dict[str, Any],
    out_dir: Path,
    skip_hierarchical: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Independently read raw CSVs and compute all summary tables + Holm-corrected tests."""
    aggregate_mvp1_1_raw_outputs(out_dir)
    raw_dir = out_dir / "raw"
    sum_dir = out_dir / "summary"
    sum_dir.mkdir(parents=True, exist_ok=True)

    per_seed = pd.read_csv(raw_dir / "per_seed_results.csv")
    per_query = pd.read_csv(raw_dir / "per_query_results.csv")
    weights_df = pd.read_csv(raw_dir / "learned_weights.csv")
    align_df = pd.read_csv(raw_dir / "oracle_alignment.csv")

    tau_path = raw_dir / "tau_sensitivity.csv"
    tau_df = pd.read_csv(tau_path) if tau_path.exists() else pd.DataFrame()
    topk_path = raw_dir / "hard_topk_ablation.csv"
    topk_df = pd.read_csv(topk_path) if topk_path.exists() else pd.DataFrame()
    mc_path = raw_dir / "mc_oracle_convergence.csv"
    mc_df = pd.read_csv(mc_path) if mc_path.exists() else pd.DataFrame()

    ci_level = float(cfg["evaluation"].get("confidence_level", 0.95))
    n_boot = int(cfg["evaluation"].get("bootstrap_resamples", 10000))
    n_hboot = int(cfg["evaluation"].get("hierarchical_bootstrap_resamples", 2000))
    boot_seed = int(cfg["evaluation"].get("bootstrap_seed", 20261202))

    # 1. main_summary.csv (recomputed independently from per_seed_results.csv)
    metric_cols = [
        "posterior_sw2",
        "posterior_sw2_sq",
        "energy_score",
        "mean_rmse",
        "cov_error",
        "corr_error",
        "variogram_score",
        "tail_error",
        "q01_err",
        "q05_err",
        "q95_err",
        "q99_err",
        "tail_coverage_error",
        "oracle_spearman",
        "topk_recall",
        "topk_jaccard",
        "n_eff_mean",
    ]
    main_rows: List[Dict[str, Any]] = []
    for sc in SCENARIO_ORDER:
        for m in METHOD_ORDER:
            sub = per_seed[(per_seed["scenario"] == sc) & (per_seed["method"] == m)].sort_values("seed")
            if sub.empty:
                continue
            row: Dict[str, Any] = {
                "scenario": sc,
                "method": m,
                "n_seeds": len(sub),
                "selected_tau_mode": float(sub["selected_tau"].mode().iloc[0]),
                "selected_tau_mean": float(sub["selected_tau"].mean()),
            }
            for col in metric_cols:
                mean, sd, lo, hi = mean_std_t_ci(sub[col].values, ci_level=ci_level)
                row[f"{col}_mean"] = mean
                row[f"{col}_std"] = sd
                row[f"{col}_ci95_low"] = lo
                row[f"{col}_ci95_high"] = hi
            main_rows.append(row)
    main_summary = pd.DataFrame(main_rows)
    main_summary.to_csv(sum_dir / "main_summary.csv", index=False)

    # 2. paired_tests.csv with Holm correction on the 8 pre-specified primary comparisons
    primary_pairs = [
        ("es_metric", "concat_euclidean"),
        ("es_metric", "mse_metric"),
    ]
    secondary_pairs = [
        ("es_metric", "euclidean"),
        ("es_metric", "stft"),
        ("mse_metric", "concat_euclidean"),
        ("mse_metric", "euclidean"),
        ("es_metric", "posterior_oracle"),
    ]
    all_pairs = primary_pairs + secondary_pairs
    eval_metrics = [
        ("posterior_sw2", True),
        ("energy_score", True),
        ("mean_rmse", True),
        ("cov_error", True),
        ("variogram_score", True),
        ("tail_error", True),
        ("oracle_spearman", False),
        ("topk_recall", False),
    ]

    paired_rows: List[Dict[str, Any]] = []
    for sc in SCENARIO_ORDER:
        sub = per_seed[per_seed["scenario"] == sc]
        for metric_col, lower_better in eval_metrics:
            for m_a, m_b in all_pairs:
                dfa = sub[sub["method"] == m_a].sort_values("seed")
                dfb = sub[sub["method"] == m_b].sort_values("seed")
                if dfa.empty or dfb.empty:
                    continue
                assert list(dfa["seed"]) == list(dfb["seed"]), f"Seed mismatch in {sc} {m_a} vs {m_b}"
                stats_res = paired_bootstrap_inference(
                    dfa[metric_col].values,
                    dfb[metric_col].values,
                    lower_is_better=lower_better,
                    n_resamples=n_boot,
                    seed=boot_seed,
                    ci_level=ci_level,
                )
                is_primary = (metric_col == "posterior_sw2") and ((m_a, m_b) in primary_pairs)
                row = {
                    "scenario": sc,
                    "metric": metric_col,
                    "method_a": m_a,
                    "method_b": m_b,
                    "is_primary_endpoint": is_primary,
                    **stats_res,
                }
                # Two-level hierarchical Bootstrap for primary endpoint comparisons
                if is_primary and (not skip_hierarchical) and len(dfa) >= 2:
                    h_mean, h_lo, h_hi = hierarchical_bootstrap_diff_ci(
                        per_query, sc, m_a, m_b, "posterior_sw2", n_resamples=n_hboot, seed=boot_seed, ci_level=ci_level
                    )
                    row["hier_boot_mean"] = h_mean
                    row["hier_boot_ci95_low"] = h_lo
                    row["hier_boot_ci95_high"] = h_hi
                else:
                    row["hier_boot_mean"] = np.nan
                    row["hier_boot_ci95_low"] = np.nan
                    row["hier_boot_ci95_high"] = np.nan
                paired_rows.append(row)

    paired_df = pd.DataFrame(paired_rows)
    paired_df["p_value_holm_signflip"] = np.nan
    paired_df["p_value_holm_ttest"] = np.nan
    prim_mask = paired_df["is_primary_endpoint"] == True  # noqa: E712
    if prim_mask.any():
        paired_df.loc[prim_mask, "p_value_holm_signflip"] = holm_bonferroni_correction(
            paired_df.loc[prim_mask, "p_value_signflip"].values
        )
        paired_df.loc[prim_mask, "p_value_holm_ttest"] = holm_bonferroni_correction(
            paired_df.loc[prim_mask, "p_value_ttest"].values
        )
    paired_df.to_csv(sum_dir / "paired_tests.csv", index=False)

    # 3. metric_comparison.csv (compact pivot table of primary and structure metrics)
    comp_cols = [
        "scenario",
        "method",
        "posterior_sw2_mean",
        "posterior_sw2_std",
        "energy_score_mean",
        "mean_rmse_mean",
        "cov_error_mean",
        "corr_error_mean",
        "variogram_score_mean",
        "tail_error_mean",
        "oracle_spearman_mean",
        "topk_recall_mean",
        "topk_jaccard_mean",
        "n_eff_mean_mean",
    ]
    metric_comp = main_summary[comp_cols].copy()
    metric_comp.to_csv(sum_dir / "metric_comparison.csv", index=False)

    # 4. scenario_structure_summary.csv (targeted structure metric per scenario + ES vs Concat / MSE)
    target_metric_map = {
        "scenario_a_mean": "mean_rmse",
        "scenario_b_variance": "cov_error",
        "scenario_c_correlation": "variogram_score",
        "scenario_d_tails": "tail_error",
    }
    struct_rows: List[Dict[str, Any]] = []
    for sc in SCENARIO_ORDER:
        t_met = target_metric_map[sc]
        p_cat = paired_df[
            (paired_df["scenario"] == sc)
            & (paired_df["metric"] == "posterior_sw2")
            & (paired_df["method_a"] == "es_metric")
            & (paired_df["method_b"] == "concat_euclidean")
        ]
        p_mse = paired_df[
            (paired_df["scenario"] == sc)
            & (paired_df["metric"] == "posterior_sw2")
            & (paired_df["method_a"] == "es_metric")
            & (paired_df["method_b"] == "mse_metric")
        ]
        p_tgt_mse = paired_df[
            (paired_df["scenario"] == sc)
            & (paired_df["metric"] == t_met)
            & (paired_df["method_a"] == "es_metric")
            & (paired_df["method_b"] == "mse_metric")
        ]
        ms_sc = main_summary[main_summary["scenario"] == sc].set_index("method")
        if p_cat.empty or p_mse.empty:
            continue
        struct_rows.append(
            {
                "scenario": sc,
                "target_structure_metric": t_met,
                "es_sw2": ms_sc.loc["es_metric", "posterior_sw2_mean"],
                "mse_sw2": ms_sc.loc["mse_metric", "posterior_sw2_mean"],
                "concat_sw2": ms_sc.loc["concat_euclidean", "posterior_sw2_mean"],
                "oracle_sw2": ms_sc.loc["posterior_oracle", "posterior_sw2_mean"],
                "es_vs_concat_sw2_pct": float(p_cat["rel_change_pct"].iloc[0]),
                "es_vs_concat_holm_p": float(p_cat["p_value_holm_signflip"].iloc[0]),
                "es_vs_concat_wins": int(p_cat["a_wins_out_of_n"].iloc[0]),
                "es_vs_mse_sw2_pct": float(p_mse["rel_change_pct"].iloc[0]),
                "es_vs_mse_holm_p": float(p_mse["p_value_holm_signflip"].iloc[0]),
                "es_vs_mse_wins": int(p_mse["a_wins_out_of_n"].iloc[0]),
                "es_vs_mse_target_pct": float(p_tgt_mse["rel_change_pct"].iloc[0]) if not p_tgt_mse.empty else np.nan,
                "es_oracle_spearman": ms_sc.loc["es_metric", "oracle_spearman_mean"],
                "mse_oracle_spearman": ms_sc.loc["mse_metric", "oracle_spearman_mean"],
                "concat_oracle_spearman": ms_sc.loc["concat_euclidean", "oracle_spearman_mean"],
            }
        )
    struct_df = pd.DataFrame(struct_rows)
    struct_df.to_csv(sum_dir / "scenario_structure_summary.csv", index=False)

    # 5. effective_sample_size.csv (overall + per-state breakdown)
    neff_rows: List[Dict[str, Any]] = []
    for sc in SCENARIO_ORDER:
        for m in METHOD_ORDER:
            sub = per_query[(per_query["scenario"] == sc) & (per_query["method"] == m)]
            if sub.empty:
                continue
            row = {
                "scenario": sc,
                "method": m,
                "n_eff_mean": float(sub["n_eff"].mean()),
                "n_eff_std": float(sub["n_eff"].std(ddof=1)),
                "n_eff_median": float(sub["n_eff"].median()),
                "n_eff_q25": float(sub["n_eff"].quantile(0.25)),
                "n_eff_q75": float(sub["n_eff"].quantile(0.75)),
            }
            for st in range(5):
                st_sub = sub[sub["true_state"] == st]
                row[f"state_{st}_neff_mean"] = float(st_sub["n_eff"].mean()) if not st_sub.empty else np.nan
            neff_rows.append(row)
    neff_df = pd.DataFrame(neff_rows)
    neff_df.to_csv(sum_dir / "effective_sample_size.csv", index=False)

    # 6. learned_weights_summary.csv
    w_cols = [
        "lambda_t",
        "lambda_f",
        "time_signal_channel_share",
        "stft_signal_channel_share",
        "total_signal_channel_share",
        "total_nuisance_channel_share",
        "stft_dc_share",
        "p_t_norm_entropy",
        "p_f_norm_entropy",
        "best_epoch",
    ]
    w_rows: List[Dict[str, Any]] = []
    for sc in SCENARIO_ORDER:
        for m in ["mse_metric", "es_metric"]:
            sub = weights_df[(weights_df["scenario"] == sc) & (weights_df["method"] == m)]
            if sub.empty:
                continue
            r: Dict[str, Any] = {"scenario": sc, "method": m, "n_seeds": len(sub)}
            for c in w_cols:
                r[f"{c}_mean"] = float(sub[c].mean())
                r[f"{c}_std"] = float(sub[c].std(ddof=1)) if len(sub) > 1 else 0.0
            w_rows.append(r)
    w_sum = pd.DataFrame(w_rows)
    w_sum.to_csv(sum_dir / "learned_weights_summary.csv", index=False)

    # 7. hard_topk_summary.csv & mc_convergence_summary.csv
    if not topk_df.empty:
        tk_sum = (
            topk_df.groupby(["scenario", "K", "method"], as_index=False)
            .agg(
                posterior_sw2_mean=("posterior_sw2", "mean"),
                posterior_sw2_std=("posterior_sw2", "std"),
                energy_score_mean=("energy_score", "mean"),
                n_eff_mean=("n_eff_mean", "mean"),
            )
        )
        tk_sum.to_csv(sum_dir / "hard_topk_summary.csv", index=False)
    else:
        tk_sum = pd.DataFrame()

    if not mc_df.empty:
        mc_sum = (
            mc_df.groupby(["scenario", "num_projections", "num_samples"], as_index=False)
            .agg(
                mean_cross_sw2=("mean_cross_sw2", "mean"),
                seed_sd_cross_sw2=("mean_cross_sw2", "std"),
                mean_self_mc_error=("mean_self_mc_error", "mean"),
            )
        )
        mc_sum.to_csv(sum_dir / "mc_convergence_summary.csv", index=False)
    else:
        mc_sum = pd.DataFrame()

    # 8. Failure cases & high-uncertainty state diagnostics
    fail_rows: List[Dict[str, Any]] = []
    for sc in SCENARIO_ORDER:
        sub = per_query[per_query["scenario"] == sc]
        if sub.empty:
            continue
        es_q = sub[sub["method"] == "es_metric"].copy()
        cat_q = sub[sub["method"] == "concat_euclidean"][["seed", "query_idx", "posterior_sw2"]].rename(
            columns={"posterior_sw2": "concat_sw2"}
        )
        m_df = es_q.merge(cat_q, on=["seed", "query_idx"], how="inner")
        m_df["diff"] = m_df["posterior_sw2"] - m_df["concat_sw2"]

        # State-level mean SW2 and entropy
        st_sw2 = m_df.groupby("true_state")["posterior_sw2"].mean()
        worst_state = int(st_sw2.idxmax())
        best_state = int(st_sw2.idxmin())
        # Correlation between posterior entropy and SW2 error
        ent_corr = float(np.corrcoef(m_df["posterior_norm_entropy"], m_df["posterior_sw2"])[0, 1])

        worse = m_df[m_df["diff"] > 0]
        better = m_df[m_df["diff"] < 0]
        fail_rows.append(
            {
                "scenario": sc,
                "total_queries": len(m_df),
                "es_better_pct": 100.0 * len(better) / max(len(m_df), 1),
                "es_worse_pct": 100.0 * len(worse) / max(len(m_df), 1),
                "worst_state_idx": worst_state,
                "worst_state_sw2": float(st_sw2.loc[worst_state]),
                "best_state_idx": best_state,
                "best_state_sw2": float(st_sw2.loc[best_state]),
                "entropy_sw2_corr": ent_corr,
                "high_ent_top20_sw2": float(
                    m_df[m_df["posterior_norm_entropy"] >= m_df["posterior_norm_entropy"].quantile(0.80)]["posterior_sw2"].mean()
                ),
                "low_ent_bot20_sw2": float(
                    m_df[m_df["posterior_norm_entropy"] <= m_df["posterior_norm_entropy"].quantile(0.20)]["posterior_sw2"].mean()
                ),
                "worst_query_sw2": float(m_df["posterior_sw2"].max()),
            }
        )
    fail_df = pd.DataFrame(fail_rows)
    fail_df.to_csv(sum_dir / "failure_cases_summary.csv", index=False)

    return {
        "per_seed": per_seed,
        "per_query": per_query,
        "weights": weights_df,
        "alignment": align_df,
        "tau": tau_df,
        "topk": topk_df,
        "mc_conv": mc_df,
        "main_summary": main_summary,
        "paired_tests": paired_df,
        "structure_summary": struct_df,
        "neff_summary": neff_df,
        "weights_summary": w_sum,
        "failure_summary": fail_df,
    }


def _bar_grid_by_scenario(
    main_summary: pd.DataFrame,
    per_seed: pd.DataFrame,
    col: str,
    ylabel: str,
    title: str,
    plot_dir: Path,
    stem: str,
    methods: Sequence[str] = METHOD_ORDER,
) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2), sharey=False)
    for ax, sc in zip(axes, SCENARIO_ORDER):
        sub_s = main_summary[main_summary["scenario"] == sc].set_index("method")
        sub_r = per_seed[per_seed["scenario"] == sc]
        x = np.arange(len(methods))
        means = [sub_s.loc[m, f"{col}_mean"] for m in methods]
        err_lo = [sub_s.loc[m, f"{col}_mean"] - sub_s.loc[m, f"{col}_ci95_low"] for m in methods]
        err_hi = [sub_s.loc[m, f"{col}_ci95_high"] - sub_s.loc[m, f"{col}_mean"] for m in methods]
        colors = [METHOD_COLORS[m] for m in methods]

        bars = ax.bar(
            x, means, yerr=[err_lo, err_hi], capsize=3.5, width=0.62,
            color=colors, alpha=0.84, edgecolor="#222222", linewidth=0.7,
        )
        rng = np.random.default_rng(7)
        max_pts = []
        for xi, m in enumerate(methods):
            vals = sub_r[sub_r["method"] == m][col].values
            jit = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(np.full_like(vals, xi, dtype=float) + jit, vals, color="#111111", s=11, alpha=0.5, zorder=5)
            max_pts.append(max(float(np.max(vals)), means[xi] + err_hi[xi]))

        y_min = min(0.0, min(means) * 1.15)
        y_top = max(max_pts) * 1.25 if max(max_pts) > 0 else 1.0
        for bar, val, mp in zip(bars, means, max_pts):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                mp + 0.025 * (y_top - y_min),
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in methods], rotation=26, ha="right")
        ax.set_title(SCENARIO_TITLES[sc])
        ax.set_ylabel(ylabel)
        ax.set_ylim(y_min, y_top)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_dual(fig, plot_dir, stem)


def generate_all_12_figures(
    cfg: Dict[str, Any],
    out_dir: Path,
    tables: Dict[str, pd.DataFrame],
) -> List[Path]:
    """Generate all 12 required figures (fig01 through fig12) in both PNG and PDF."""
    plot_dir = out_dir / "plots"
    weights_dir = out_dir / "weights" / "learned_parameters"
    main_summary = tables["main_summary"]
    per_seed = tables["per_seed"]
    per_query = tables["per_query"]
    tau_df = tables["tau"]

    # Fig 01: Data generation schematic across the 4 controlled scenarios
    apply_style()
    hm = build_calibrated_history_model(cfg["data"])
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    state_colors = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD"]
    h_ax = np.arange(1, int(cfg["data"]["prediction_length"]) + 1)
    rng_f1 = np.random.default_rng(20261201)

    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        gen = create_scenario_generator(sc, cfg["data"], history_model=hm)
        if sc == "scenario_a_mean":
            for k in range(5):
                mu = gen.component_means[k].reshape(gen.H, gen.C_Y)[:, 0]
                ax.plot(h_ax, mu, color=state_colors[k], linewidth=2.0, label=f"State {k+1}")
            ax.set_ylabel("Conditional Mean E[Y | z=k] (Ch 1)")
            ax.set_xlabel("Forecast Step h")
        elif sc == "scenario_b_variance":
            for k in range(5):
                samps = gen.sample_component(k, 400, rng_f1).reshape(400, gen.H, gen.C_Y)[:, :, 0]
                q10, q90 = np.quantile(samps, [0.10, 0.90], axis=0)
                ax.fill_between(h_ax, q10, q90, color=state_colors[k], alpha=0.18, label=f"z={k+1} (sigma={gen.sigmas[k]:.1f})")
                ax.plot(h_ax, q90, color=state_colors[k], linewidth=1.2)
            ax.set_ylabel("10-90% Predictive Band (Mean=0)")
            ax.set_xlabel("Forecast Step h")
        elif sc == "scenario_c_correlation":
            lags = np.arange(0, 17)
            for k in range(5):
                acf = gen.rhos[k] ** lags
                ax.plot(lags, acf, color=state_colors[k], marker="o", markersize=3.5, linewidth=1.8, label=f"z={k+1} (rho={gen.rhos[k]:+.2f})")
            ax.axhline(0.0, color="#333333", linestyle=":", linewidth=1.0)
            ax.set_ylabel("Temporal Autocorrelation R(lag)")
            ax.set_xlabel("Temporal Lag")
        else:
            x_grid = np.linspace(-5.5, 5.5, 400)
            from scipy.stats import norm as _norm, t as _t
            for k in range(5):
                nu = gen.component_nus[k]
                if nu is None:
                    pdf = _norm.pdf(x_grid)
                    lbl = f"z={k+1} (Gaussian, nu=inf)"
                else:
                    sc_f = np.sqrt((nu - 2.0) / nu)
                    pdf = _t.pdf(x_grid / sc_f, df=nu) / sc_f
                    lbl = f"z={k+1} (t_nu, nu={int(nu)})"
                ax.semilogy(x_grid, np.maximum(pdf, 1e-6), color=state_colors[k], linewidth=1.8, label=lbl)
            ax.set_ylim(1e-4, 1.0)
            ax.set_ylabel("Log Marginal Density (Mean=0, Var=1)")
            ax.set_xlabel("Future Value Y_{h,c}")
        ax.set_title(SCENARIO_TITLES[sc])
        ax.legend(loc="best", fontsize=7.8, frameon=True)
    fig.suptitle(f"Figure 1: Four Controlled Future Distribution Scenarios (Shared History Pilot Entropy = {hm.pilot_norm_entropy:.3f})", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_dual(fig, plot_dir, "fig01_data_generation")

    # Fig 02: Exact Posterior Predictive Distribution P(Y | X) for contrasting historical windows
    apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.8))
    first_seed = int(cfg["training"]["seeds"][0])
    gen_a = create_scenario_generator("scenario_a_mean", cfg["data"], history_model=hm)
    sp_a = generate_mvp1_1_splits(gen_a, cfg["data"], seed=first_seed, sizes_override={"metric_train": 10, "reference": 10, "validation": 10, "test": 100})
    X_ex = sp_a["test"].histories
    ent_ex = hm.normalized_posterior_entropy(X_ex)
    q_ex = hm.posterior_prob(X_ex)
    idx_low_ent = int(np.argmin(ent_ex))
    idx_high_ent = int(np.argmax(ent_ex))

    for col, sc in enumerate(SCENARIO_ORDER):
        gen = create_scenario_generator(sc, cfg["data"], history_model=hm)
        orc = PosteriorOracle(gen)
        samp = orc.posterior_predictive_samples(X_ex[[idx_low_ent, idx_high_ent]], 512, np.random.default_rng(100 + col))
        for row, (idx_pick, tag) in enumerate([(0, f"Low-Entropy X (H/log5={ent_ex[idx_low_ent]:.2f})"), (1, f"High-Entropy X (H/log5={ent_ex[idx_high_ent]:.2f})")]):
            ax = axes[row, col]
            s_ch0 = samp[idx_pick, :, :, 0]  # (512, H)
            q05, q25, q50, q75, q95 = np.quantile(s_ch0, [0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
            ax.fill_between(h_ax, q05, q95, color="#4C78A8", alpha=0.22, label="5-95% Band")
            ax.fill_between(h_ax, q25, q75, color="#4C78A8", alpha=0.45, label="25-75% Band")
            ax.plot(h_ax, q50, color="#111111", linewidth=1.8, label="Posterior Median")
            if row == 0:
                ax.set_title(f"{SCENARIO_TITLES[sc]}\n{tag}", fontsize=9.2)
            else:
                ax.set_title(tag, fontsize=9.0)
                ax.set_xlabel("Forecast Step h")
            if col == 0:
                ax.set_ylabel("P(Y | X) Ch 1")
            if row == 0 and col == 0:
                ax.legend(loc="upper left", fontsize=7.5)
    fig.suptitle("Figure 2: Exact Posterior Predictive Distributions P(Y | X) Under Low vs. High Posterior Uncertainty", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_dual(fig, plot_dir, "fig02_posterior_distribution")

    # Fig 03: Main Posterior-SW2
    _bar_grid_by_scenario(
        main_summary, per_seed, "posterior_sw2",
        ylabel="Posterior-SW2 (MC-SW2, lower is better)",
        title="Figure 3: Primary Metric — Posterior-SW2 Across Six Methods and Four Scenarios (Mean +/- 95% CI)",
        plot_dir=plot_dir, stem="fig03_main_posterior_sw2",
    )

    # Fig 04: Test Energy Score
    _bar_grid_by_scenario(
        main_summary, per_seed, "energy_score",
        ylabel="Test Energy Score (lower is better)",
        title="Figure 4: Probabilistic Forecast Quality — Test Energy Score Across Six Methods",
        plot_dir=plot_dir, stem="fig04_energy_score",
    )

    # Fig 05: Mean RMSE (row 0) & Covariance Relative Error (row 1)
    apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6))
    for row, (col, ylab) in enumerate([("mean_rmse", "Conditional Mean RMSE"), ("cov_error", "Relative Cov Error (Frobenius)")]):
        for c_idx, sc in enumerate(SCENARIO_ORDER):
            ax = axes[row, c_idx]
            sub_s = main_summary[main_summary["scenario"] == sc].set_index("method")
            x = np.arange(len(METHOD_ORDER))
            means = [sub_s.loc[m, f"{col}_mean"] for m in METHOD_ORDER]
            stds = [sub_s.loc[m, f"{col}_std"] for m in METHOD_ORDER]
            bars = ax.bar(x, means, yerr=stds, capsize=3, width=0.6, color=[METHOD_COLORS[m] for m in METHOD_ORDER], alpha=0.85, edgecolor="#222222", linewidth=0.7)
            y_top = max([m + s for m, s in zip(means, stds)]) * 1.24
            for b, v, s in zip(bars, means, stds):
                ax.text(b.get_x() + b.get_width() / 2.0, v + s + 0.02 * y_top, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
            ax.set_ylim(0, y_top)
            ax.set_xticks(x)
            ax.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER], rotation=26, ha="right")
            if row == 0:
                ax.set_title(SCENARIO_TITLES[sc])
            if c_idx == 0:
                ax.set_ylabel(ylab)
    fig.suptitle("Figure 5: First-Order (Conditional Mean RMSE) and Second-Order (Covariance Error) Decomposition", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_dual(fig, plot_dir, "fig05_mean_covariance")

    # Fig 06: Variogram Score
    _bar_grid_by_scenario(
        main_summary, per_seed, "variogram_score",
        ylabel="Variogram Score (p=0.5, lower is better)",
        title="Figure 6: Temporal Dependence Evaluation — Variogram Score (Lags 1, 2, 4, 8, 16)",
        plot_dir=plot_dir, stem="fig06_variogram_score",
    )

    # Fig 07: Tail Quantile Error (aggregate + extreme q01/q99 comparison)
    apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6))
    for row, (col, ylab) in enumerate([("tail_error", "Mean Tail Quantile MAE (q01,05,95,99)"), ("q99_err", "Extreme 0.99 Quantile MAE")]):
        for c_idx, sc in enumerate(SCENARIO_ORDER):
            ax = axes[row, c_idx]
            sub_s = main_summary[main_summary["scenario"] == sc].set_index("method")
            x = np.arange(len(METHOD_ORDER))
            means = [sub_s.loc[m, f"{col}_mean"] for m in METHOD_ORDER]
            stds = [sub_s.loc[m, f"{col}_std"] for m in METHOD_ORDER]
            bars = ax.bar(x, means, yerr=stds, capsize=3, width=0.6, color=[METHOD_COLORS[m] for m in METHOD_ORDER], alpha=0.85, edgecolor="#222222", linewidth=0.7)
            y_top = max([m + s for m, s in zip(means, stds)]) * 1.24
            for b, v, s in zip(bars, means, stds):
                ax.text(b.get_x() + b.get_width() / 2.0, v + s + 0.02 * y_top, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
            ax.set_ylim(0, y_top)
            ax.set_xticks(x)
            ax.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER], rotation=26, ha="right")
            if row == 0:
                ax.set_title(SCENARIO_TITLES[sc])
            if c_idx == 0:
                ax.set_ylabel(ylab)
    fig.suptitle("Figure 7: Non-Gaussian Tail Estimation — Analytical Marginal Quantile Errors", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_dual(fig, plot_dir, "fig07_tail_quantile")

    # Fig 08: Distance alignment with Posterior Oracle (Spearman)
    _bar_grid_by_scenario(
        main_summary, per_seed, "oracle_spearman",
        ylabel="Spearman Corr with Posterior Oracle Distance (higher is better)",
        title="Figure 8: Alignment Between History Context Distance and True Posterior-SW2 Distance",
        plot_dir=plot_dir, stem="fig08_metric_oracle_alignment",
        methods=["euclidean", "stft", "concat_euclidean", "mse_metric", "es_metric"],
    )

    # Fig 09: Neighbor retrieval quality (Top-30 Recall & Jaccard)
    apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6))
    non_oracle = ["euclidean", "stft", "concat_euclidean", "mse_metric", "es_metric"]
    for row, (col, ylab) in enumerate([("topk_recall", "Top-30 Neighbor Recall"), ("topk_jaccard", "Top-30 Neighbor Jaccard")]):
        for c_idx, sc in enumerate(SCENARIO_ORDER):
            ax = axes[row, c_idx]
            sub_s = main_summary[main_summary["scenario"] == sc].set_index("method")
            x = np.arange(len(non_oracle))
            means = [sub_s.loc[m, f"{col}_mean"] for m in non_oracle]
            stds = [sub_s.loc[m, f"{col}_std"] for m in non_oracle]
            bars = ax.bar(x, means, yerr=stds, capsize=3, width=0.58, color=[METHOD_COLORS[m] for m in non_oracle], alpha=0.85, edgecolor="#222222", linewidth=0.7)
            y_top = min(1.12, max([m + s for m, s in zip(means, stds)]) * 1.25 + 0.03)
            for b, v, s in zip(bars, means, stds):
                ax.text(b.get_x() + b.get_width() / 2.0, v + s + 0.02 * y_top, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            ax.set_ylim(0, y_top)
            ax.set_xticks(x)
            ax.set_xticklabels([METHOD_LABELS[m] for m in non_oracle], rotation=22, ha="right")
            if row == 0:
                ax.set_title(SCENARIO_TITLES[sc])
            if c_idx == 0:
                ax.set_ylabel(ylab)
    fig.suptitle("Figure 9: Neighborhood Retrieval Quality Relative to Posterior Oracle Top-30 Neighbors", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_dual(fig, plot_dir, "fig09_neighbor_recall")

    # Fig 10: Learned weights (Group lambda_t/lambda_f, Signal vs Nuisance channel share, Time & STFT profiles)
    apply_style()
    seeds = sorted(per_seed["seed"].unique())
    fig, axes = plt.subplots(4, 3, figsize=(14.5, 11.5))
    for row, sc in enumerate(SCENARIO_ORDER):
        # Load ES-Metric & MSE-Metric weights across seeds
        es_pt, es_pf, es_lamt, mse_lamt, es_sig, mse_sig = [], [], [], [], [], []
        hist_shape = stft_shape = None
        for s in seeds:
            p_es = weights_dir / f"{sc}_seed{s}_es_metric.npz"
            p_ms = weights_dir / f"{sc}_seed{s}_mse_metric.npz"
            if p_es.exists():
                d = np.load(p_es)
                es_pt.append(d["p_t"])
                es_pf.append(d["p_f"])
                es_lamt.append(float(d["lambda_t"]))
                hist_shape = tuple(int(v) for v in d["history_shape"])
                stft_shape = tuple(int(v) for v in d["stft_shape"])
                L, C_X = hist_shape
                n_ch, n_f, n_t = stft_shape
                sig_t = d["p_t"].reshape(L, C_X)[:, :2].sum()
                sig_f = d["p_f"].reshape(n_ch, n_f, n_t)[:2].sum()
                es_sig.append(float(d["lambda_t"]) * sig_t + float(d["lambda_f"]) * sig_f)
            if p_ms.exists():
                dm = np.load(p_ms)
                mse_lamt.append(float(dm["lambda_t"]))
                L, C_X = tuple(int(v) for v in dm["history_shape"])
                n_ch, n_f, n_t = tuple(int(v) for v in dm["stft_shape"])
                sig_t = dm["p_t"].reshape(L, C_X)[:, :2].sum()
                sig_f = dm["p_f"].reshape(n_ch, n_f, n_t)[:2].sum()
                mse_sig.append(float(dm["lambda_t"]) * sig_t + float(dm["lambda_f"]) * sig_f)

        # Col 0: Signal-channel total weight share & Time group weight (MSE vs ES)
        ax0 = axes[row, 0]
        cats = ["MSE: Time\n(lam_t)", "ES: Time\n(lam_t)", "MSE: Signal\nCh 0-1", "ES: Signal\nCh 0-1"]
        vals_m = [np.mean(mse_lamt), np.mean(es_lamt), np.mean(mse_sig), np.mean(es_sig)]
        vals_s = [np.std(mse_lamt, ddof=1) if len(mse_lamt) > 1 else 0.0,
                  np.std(es_lamt, ddof=1) if len(es_lamt) > 1 else 0.0,
                  np.std(mse_sig, ddof=1) if len(mse_sig) > 1 else 0.0,
                  np.std(es_sig, ddof=1) if len(es_sig) > 1 else 0.0]
        bars = ax0.bar(cats, vals_m, yerr=vals_s, capsize=3, color=["#B279A2", "#E45756", "#8C564B", "#2CA02C"], alpha=0.85, edgecolor="#222222", width=0.58)
        ax0.axhline(0.5, color="#555555", linestyle="--", linewidth=1.0)
        for b, v, sd in zip(bars, vals_m, vals_s):
            ax0.text(b.get_x() + b.get_width() / 2.0, v + sd + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax0.set_ylim(0, 1.18)
        ax0.set_ylabel(SCENARIO_TITLES[sc])
        if row == 0:
            ax0.set_title("Group & Signal-Channel Shares")

        # Col 1: ES-Metric Time-domain weight profile (Signal Ch 0-1 vs Nuisance Ch 2-3)
        ax1 = axes[row, 1]
        L, C_X = hist_shape
        pt_arr = np.stack(es_pt, axis=0).reshape(len(es_pt), L, C_X)
        sig_prof = pt_arr[:, :, :2].sum(axis=2)
        nui_prof = pt_arr[:, :, 2:].sum(axis=2)
        t_ax = np.arange(L)
        ax1.plot(t_ax, sig_prof.mean(axis=0), color="#E45756", linewidth=1.7, label="Signal Ch 0-1")
        ax1.plot(t_ax, nui_prof.mean(axis=0), color="#777777", linewidth=1.4, linestyle="--", label="Nuisance Ch 2-3")
        if row == 0:
            ax1.set_title("ES-Metric Temporal Weights p_t")
            ax1.legend(loc="upper right", fontsize=7.5)
        if row == 3:
            ax1.set_xlabel("History Step t")

        # Col 2: ES-Metric STFT frequency-bin weights (Signal Ch 0-1 vs Nuisance Ch 2-3)
        ax2 = axes[row, 2]
        n_ch, n_f, n_t = stft_shape
        pf_arr = np.stack(es_pf, axis=0).reshape(len(es_pf), n_ch, n_f, n_t)
        sig_f_bins = pf_arr[:, :2, :, :].sum(axis=(1, 3))  # (S, n_f)
        nui_f_bins = pf_arr[:, 2:, :, :].sum(axis=(1, 3))  # (S, n_f)
        f_ax = np.arange(n_f)
        ax2.plot(f_ax, sig_f_bins.mean(axis=0), color="#F58518", marker="o", markersize=4, linewidth=1.8, label="Signal Ch 0-1")
        ax2.plot(f_ax, nui_f_bins.mean(axis=0), color="#777777", marker="x", markersize=4, linewidth=1.4, linestyle="--", label="Nuisance Ch 2-3")
        if row == 0:
            ax2.set_title("ES-Metric STFT Frequency-Bin Weights p_f")
            ax2.legend(loc="upper right", fontsize=7.5)
        if row == 3:
            ax2.set_xlabel("STFT Frequency Bin (0 = DC)")

    fig.suptitle("Figure 10: Learned Feature Weights — Group Balance, Signal vs. Nuisance Channels, Time & STFT Profiles", fontsize=12.5, fontweight="bold", y=1.005)
    fig.tight_layout()
    save_dual(fig, plot_dir, "fig10_learned_weights")

    # Fig 11: Effective Sample Size (tau -> N_eff -> Posterior-SW2)
    apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.1))
    for ax, sc in zip(axes, SCENARIO_ORDER):
        if not tau_df.empty:
            sub = tau_df[tau_df["scenario"] == sc]
            for m in METHOD_ORDER:
                msub = sub[sub["method"] == m].groupby("tau")[["n_eff_mean", "posterior_sw2"]].mean().sort_index()
                if msub.empty:
                    continue
                ax.plot(
                    msub["n_eff_mean"].values,
                    msub["posterior_sw2"].values,
                    color=METHOD_COLORS[m],
                    marker=METHOD_MARKERS[m],
                    linewidth=1.8,
                    markersize=5.5,
                    label=METHOD_LABELS[m],
                )
        ax.set_xscale("log")
        ax.set_title(SCENARIO_TITLES[sc])
        ax.set_xlabel("Effective Sample Size N_eff (log scale)")
        ax.set_ylabel("Posterior-SW2 (lower is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Figure 11: Temperature Sensitivity — Effective Sample Size (N_eff) vs. Posterior-SW2 (tau = 0.05..1.6)", fontsize=12.2, fontweight="bold", y=1.12)
    fig.tight_layout()
    save_dual(fig, plot_dir, "fig11_effective_sample_size")

    # Fig 12: Seed stability across 10 random seeds
    apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.1))
    for ax, sc in zip(axes, SCENARIO_ORDER):
        sub = per_seed[per_seed["scenario"] == sc]
        seeds_sc = sorted(sub["seed"].unique())
        for m in METHOD_ORDER:
            msub = sub[sub["method"] == m].set_index("seed").reindex(seeds_sc)
            ax.plot(
                seeds_sc,
                msub["posterior_sw2"].values,
                color=METHOD_COLORS[m],
                marker=METHOD_MARKERS[m],
                linewidth=1.6,
                markersize=4.5,
                label=METHOD_LABELS[m],
            )
        ax.set_title(SCENARIO_TITLES[sc])
        ax.set_xlabel("Random Seed")
        ax.set_ylabel("Posterior-SW2")
        ax.tick_params(axis="x", rotation=35)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Figure 12: Cross-Seed Stability of Posterior-SW2 Across All Random Seeds", fontsize=12.5, fontweight="bold", y=1.12)
    fig.tight_layout()
    save_dual(fig, plot_dir, "fig12_seed_stability")

    return sorted(plot_dir.glob("fig*"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze DCLF-MVP1.1 raw results and plot 12 figures.")
    parser.add_argument("--config", type=str, default="experiments/mvp1_1/config/mvp1_1.yaml")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional override output directory.")
    parser.add_argument("--skip-hierarchical", action="store_true", help="Skip hierarchical bootstrap (for smoke test).")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = load_mvp1_1_config(cfg_path)

    out_dir = Path(args.output_dir) if args.output_dir else (REPO_ROOT / cfg["experiment"]["output_dir"])
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    tables = compute_all_summaries(cfg, out_dir, skip_hierarchical=args.skip_hierarchical)
    figs = generate_all_12_figures(cfg, out_dir, tables)

    print("=== Main Posterior-SW2 & Structure Summary ===")
    print(tables["structure_summary"].to_string(index=False))
    print("\n=== Primary 8 Holm-Corrected Paired Comparisons (Posterior-SW2) ===")
    prim = tables["paired_tests"][tables["paired_tests"]["is_primary_endpoint"] == True]  # noqa: E712
    print(
        prim[
            [
                "scenario",
                "method_a",
                "method_b",
                "mean_diff_a_minus_b",
                "rel_change_pct",
                "boot_ci95_low",
                "boot_ci95_high",
                "p_value_signflip",
                "p_value_holm_signflip",
                "cohen_d_paired",
                "a_wins_out_of_n",
            ]
        ].to_string(index=False)
    )
    print(f"\nGenerated {len(figs)} figure files in {out_dir / 'plots'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
