"""All 18 publication-quality figure generators for DCLF-MVP-1.3 (PNG 300 DPI + PDF)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.mvp1_3_structure_scoring.src.utils.plotting import (
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_ORDER_8,
    METHOD_SHORT,
    SCENARIO_LABELS,
    SCENARIO_ORDER,
    SCENARIO_SHORT,
    SCORE_COLORS,
    save_dual_figure,
    setup_publication_style,
)

SCORE_ORDER_7 = ["es", "vs", "qs", "tw", "es_vs", "es_tw", "fcdm"]
SCORE_LABELS = {
    "es": "ES",
    "vs": "VS",
    "qs": "QS",
    "tw": "TWCRPS",
    "es_vs": "ES+VS",
    "es_tw": "ES+TW",
    "fcdm": "FCDM",
}


def _plot_single_scenario_score_sensitivity(
    diag_sum: pd.DataFrame,
    diag_seed: pd.DataFrame,
    scenario: str,
    stem: str,
    plots_dir: Path,
) -> None:
    sub_s = diag_sum[(diag_sum["scenario"] == scenario)].set_index("score_type")
    sub_p = diag_seed[(diag_seed["scenario"] == scenario)]
    x = np.arange(len(SCORE_ORDER_7))
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))
    metrics = [
        ("spearman", "spearman_vs_sw2", "Spearman vs Analytic SW2 (↑)"),
        ("rank_acc", "pairwise_rank_acc", "Pairwise Ranking Accuracy (↑)"),
        ("roc_auc", "state_roc_auc", "Aux: State Separation ROC-AUC (↑)"),
    ]
    rng = np.random.default_rng(13)
    for ax, (pref, raw_col, ylabel) in zip(axes, metrics):
        means = [float(sub_s.loc[s, f"{pref}_mean"]) for s in SCORE_ORDER_7]
        stds = [float(sub_s.loc[s, f"{pref}_std"]) for s in SCORE_ORDER_7]
        cols = [SCORE_COLORS[s] for s in SCORE_ORDER_7]
        ax.bar(x, means, yerr=stds, capsize=3.5, color=cols, alpha=0.86, edgecolor="#222222", lw=0.7)
        for xi, s in enumerate(SCORE_ORDER_7):
            vals = sub_p[sub_p["score_type"] == s][raw_col].values
            ax.scatter(np.full_like(vals, xi, dtype=float) + rng.uniform(-0.14, 0.14, len(vals)),
                       vals, s=12, color="#111111", alpha=0.55, zorder=4)
            ax.text(xi, min(1.06, means[xi] + stds[xi] + 0.02), f"{means[xi]:.3f}",
                    ha="center", va="bottom", fontsize=7.6)
        ax.set_xticks(x)
        ax.set_xticklabels([SCORE_LABELS[s] for s in SCORE_ORDER_7], rotation=22, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, 1.15)
        ax.set_title(ylabel.split(" (")[0])

    fig.suptitle(f"Oracle-Level Score Sensitivity — {SCENARIO_LABELS[scenario]} (n=10 Seeds, Mean ± SD)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_dual_figure(fig, plots_dir, stem)


def plot_fig01_to_fig04_score_sensitivity(
    diag_sum: pd.DataFrame, diag_seed: pd.DataFrame, plots_dir: Path
) -> None:
    mapping = [
        ("scenario_a_mean", "fig01_score_sensitivity_A"),
        ("scenario_b_variance", "fig02_score_sensitivity_B"),
        ("scenario_c_correlation", "fig03_score_sensitivity_C"),
        ("scenario_d_tails", "fig04_score_sensitivity_D"),
    ]
    for sc, stem in mapping:
        _plot_single_scenario_score_sensitivity(diag_sum, diag_seed, sc, stem, plots_dir)


def plot_fig05_variogram_lag_analysis(lag_df: pd.DataFrame, plots_dir: Path) -> None:
    order = ["lag_1", "lag_2", "lag_4", "lag_8", "lag_16", "cross_var"]
    sub = lag_df.set_index("group").reindex([g for g in order if g in set(lag_df["group"])])
    x = np.arange(len(sub))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2))
    cols = ["#1b9e77", "#66a61e", "#7570b3", "#e7298a", "#d95f02", "#7f7f7f"][: len(sub)]

    axes[0].bar(x, sub["pure_offdiag_mean"], color=cols, alpha=0.86, edgecolor="#222222", lw=0.7)
    for xi, v in enumerate(sub["pure_offdiag_mean"]):
        axes[0].text(xi, v + 0.015 * max(sub["pure_offdiag_mean"].max(), 1e-4), f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("(a) Mean Pure-State VS Divergence by Pair Group (↑)")
    axes[0].set_ylabel("Mean Off-Diag D_VS")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(list(sub.index), rotation=20, ha="right")

    w = 0.36
    axes[1].bar(x - w / 2, sub["d_state0_vs_state4"], width=w, color="#4c72b0", edgecolor="#222", lw=0.6, label="rho=-0.70 vs +0.70")
    axes[1].bar(x + w / 2, sub["d_state2_vs_state4"], width=w, color="#dd8452", edgecolor="#222", lw=0.6, label="rho=0.00 vs +0.70")
    axes[1].set_title("(b) Extreme vs Moderate AR(1) Pairwise Separation (↑)")
    axes[1].set_ylabel("Pure-State D_VS")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(list(sub.index), rotation=20, ha="right")
    axes[1].legend(frameon=True)

    fig.suptitle("Scenario C: Variogram Score Sensitivity Across Temporal Lags & Cross-Variable Pairs")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_dual_figure(fig, plots_dir, "fig05_variogram_lag_analysis")


def plot_fig06_tail_quantile_analysis(
    quant_df: pd.DataFrame, kappa_df: pd.DataFrame, plots_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    qd = quant_df[quant_df["scenario"] == "scenario_d_tails"].sort_values("tau")
    x = np.arange(len(qd))
    axes[0].bar(x, qd["d_state0_vs_state4"], color="#8172b3", alpha=0.88, edgecolor="#222", lw=0.7)
    for xi, v in enumerate(qd["d_state0_vs_state4"]):
        axes[0].text(xi, v + 0.02 * max(qd["d_state0_vs_state4"].max(), 1e-6), f"{v:.2e}",
                     ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{t:.2f}" for t in qd["tau"]])
    axes[0].set_xlabel("Quantile Level tau")
    axes[0].set_ylabel("Pure-State D_QS(nu=3 vs Gaussian) (↑)")
    axes[0].set_title("(a) Scenario D Quantile-Level Tail Identifiability")

    kd = kappa_df[kappa_df["scenario"] == "scenario_d_tails"].sort_values("kappa")
    axes[1].plot(kd["kappa"], kd["spearman_vs_sw2"], marker="o", lw=2.0, color="#c44e52", label="Spearman vs SW2 (↑)")
    axes[1].plot(kd["kappa"], kd["pairwise_rank_acc"], marker="s", lw=2.0, color="#4c72b0", label="Pairwise Rank Acc (↑)")
    axes[1].plot(kd["kappa"], kd["state_roc_auc"], marker="^", lw=2.0, color="#55a868", label="State ROC-AUC (↑)")
    axes[1].set_xticks(kd["kappa"].values)
    axes[1].set_xlabel("Tail Weight Multiplier kappa (Validation Sensitivity)")
    axes[1].set_ylabel("Diagnostic Score (↑)")
    axes[1].set_ylim(0.5, 1.03)
    axes[1].set_title("(b) Scenario D TWCRPS Sensitivity to kappa in {1,2,4,8}")
    axes[1].legend(loc="lower right", frameon=True)

    fig.suptitle("Scenario D: Quantile-Resolved Tail Identifiability & TWCRPS kappa Sensitivity")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_dual_figure(fig, plots_dir, "fig06_tail_quantile_analysis")


def plot_fig07_es_qmc_convergence(es_conv_df: pd.DataFrame, plots_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    sc_list = list(es_conv_df["scenario"].unique())
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"]
    for sc, col in zip(sc_list, palette):
        sub = es_conv_df[es_conv_df["scenario"] == sc].sort_values("power_level")
        axes[0].plot(sub["power_level"], sub["max_scramble_se"], marker="o", lw=1.9, color=col, label=SCENARIO_SHORT.get(sc, sc))
        sub_nz = sub[sub["rel_frob_err_vs_max"] > 0]
        if not sub_nz.empty:
            axes[1].plot(sub_nz["power_level"], sub_nz["rel_frob_err_vs_max"], marker="s", lw=1.9, color=col, label=SCENARIO_SHORT.get(sc, sc))

    p_vals = sorted(es_conv_df["power_level"].unique())
    axes[0].set_yscale("log")
    axes[0].set_xticks(p_vals)
    axes[0].set_xticklabels([f"2^{p}" for p in p_vals])
    axes[0].set_xlabel("Sobol Samples per Scramble (4 Scrambles)")
    axes[0].set_ylabel("Max Scramble Standard Error (↓)")
    axes[0].set_title("(a) ES G-Matrix QMC Standard Error")
    axes[0].legend(frameon=True)

    axes[1].set_yscale("log")
    axes[1].set_xticks(p_vals[:-1])
    axes[1].set_xticklabels([f"2^{p}" for p in p_vals[:-1]])
    axes[1].set_xlabel("Sobol Samples per Scramble vs 2^18 Ref")
    axes[1].set_ylabel("Rel. Frobenius Error vs 2^18 (↓)")
    axes[1].set_title("(b) Relative Convergence vs 2^18 Reference")
    axes[1].legend(frameon=True)

    fig.suptitle("Energy Score Scrambled Sobol QMC Convergence Across 2^12 - 2^18 (4 Scrambles, float64)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_dual_figure(fig, plots_dir, "fig07_es_qmc_convergence")


def plot_fig08_oracle_score_correlation(corr_df: pd.DataFrame, plots_dir: Path) -> None:
    order = ["SW2", "ES", "VS", "QS", "TWCRPS", "ES+VS", "ES+TW", "FCDM"]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.6))
    for ax, sc in zip(axes.flat, SCENARIO_ORDER):
        sub = corr_df[corr_df["scenario"] == sc]
        piv = sub.pivot(index="score_a", columns="score_b", values="spearman").reindex(index=order, columns=order)
        mat = piv.values
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="YlGnBu")
        for i in range(len(order)):
            for j in range(len(order)):
                v = mat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v > 0.6 else "black", fontsize=7.6)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=30, ha="right")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order)
        ax.set_title(SCENARIO_LABELS[sc])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle("Pairwise Spearman Correlation Among Oracle Score Divergences & Analytic SW2")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_dual_figure(fig, plots_dir, "fig08_oracle_score_correlation")


def plot_fig09_score_complementarity(diag_sum: pd.DataFrame, plots_dir: Path) -> None:
    sc_all = SCENARIO_ORDER + ["scenario_e_corr_tails"]
    sc_present = [s for s in sc_all if s in set(diag_sum["scenario"])]
    scores = ["es", "vs", "tw", "es_vs", "es_tw", "fcdm"]
    x = np.arange(len(sc_present))
    w = 0.13
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.5))

    for ax, col, title in [
        (axes[0], "spearman", "(a) Oracle Distance Spearman vs SW2 (↑)"),
        (axes[1], "rank_acc", "(b) Oracle Pairwise Ranking Accuracy (↑)"),
    ]:
        for si, s in enumerate(scores):
            sub = diag_sum[diag_sum["score_type"] == s].set_index("scenario")
            means = [float(sub.loc[sc, f"{col}_mean"]) for sc in sc_present]
            stds = [float(sub.loc[sc, f"{col}_std"]) for sc in sc_present]
            ax.bar(x + (si - 2.5) * w, means, width=w, yerr=stds, capsize=2.0,
                   color=SCORE_COLORS[s], alpha=0.88, edgecolor="#222", lw=0.5, label=SCORE_LABELS[s])
        ax.set_xticks(x)
        ax.set_xticklabels([SCENARIO_SHORT[sc] for sc in sc_present], rotation=18, ha="right")
        ax.set_ylabel("Score (↑)")
        ax.set_ylim(0.0, 1.08)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=6, frameon=True)
    fig.suptitle("Score Complementarity Across A/B/C/D and Auxiliary E (Corr + Tails), n=10 Seeds", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save_dual_figure(fig, plots_dir, "fig09_score_complementarity")


def _plot_8methods_bar_2x2(
    summary_df: pd.DataFrame,
    per_seed_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    stem: str,
    plots_dir: Path,
    include_oracle: bool = False,
) -> None:
    methods = METHOD_ORDER_8 + (["posterior_oracle"] if include_oracle else [])
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    rng = np.random.default_rng(17)
    x = np.arange(len(methods))

    for ax, sc in zip(axes.flat, SCENARIO_ORDER):
        s_sub = summary_df[summary_df["scenario"] == sc].set_index("method")
        p_sub = per_seed_df[per_seed_df["scenario"] == sc]
        means = [float(s_sub.loc[m, f"{metric}_mean"]) for m in methods]
        ci_lo = [max(0.0, float(s_sub.loc[m, f"{metric}_mean"] - s_sub.loc[m, f"{metric}_ci95_low"])) for m in methods]
        ci_hi = [max(0.0, float(s_sub.loc[m, f"{metric}_ci95_high"] - s_sub.loc[m, f"{metric}_mean"])) for m in methods]
        cols = [METHOD_COLORS[m] for m in methods]

        ax.bar(x, means, yerr=[ci_lo, ci_hi], capsize=3.0, color=cols, alpha=0.86, edgecolor="#222", lw=0.6)
        for xi, m in enumerate(methods):
            vals = p_sub[p_sub["method"] == m][metric].values
            ax.scatter(np.full_like(vals, xi, dtype=float) + rng.uniform(-0.15, 0.15, len(vals)),
                       vals, s=11, color="#111111", alpha=0.5, zorder=4)
            y_top = means[xi] + ci_hi[xi]
            span = max(1e-4, max(means) - min(0.0, min(means)))
            ax.text(xi, y_top + 0.02 * span, f"{means[xi]:.3f}", ha="center", va="bottom", fontsize=7.2)

        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_SHORT[m] for m in methods], rotation=22, ha="right")
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel(ylabel)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 1.15 if ymax > 0 else ymax + 0.1)

    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_dual_figure(fig, plots_dir, stem)


def plot_fig10_metric_spearman(summary_df: pd.DataFrame, per_seed_df: pd.DataFrame, plots_dir: Path) -> None:
    _plot_8methods_bar_2x2(
        summary_df,
        per_seed_df,
        metric="distance_spearman",
        ylabel="Distance Spearman vs Oracle SW2 (↑)",
        title="Eight Metric Methods: Distance Spearman vs Analytic Posterior Oracle (n=10 Seeds, 95% t-CI)",
        stem="fig10_metric_spearman",
        plots_dir=plots_dir,
        include_oracle=False,
    )


def _plot_8methods_topk(
    summary_df: pd.DataFrame, prefix: str, ylabel: str, title: str, stem: str, plots_dir: Path
) -> None:
    ks = [10, 30, 50]
    k_cols = ["#4c72b0", "#dd8452", "#55a868"]
    x = np.arange(len(METHOD_ORDER_8))
    w = 0.25
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4))
    for ax, sc in zip(axes.flat, SCENARIO_ORDER):
        s_sub = summary_df[summary_df["scenario"] == sc].set_index("method")
        ymax = 0.0
        for ki, k in enumerate(ks):
            col = f"{prefix}_at_{k}"
            means = [float(s_sub.loc[m, f"{col}_mean"]) for m in METHOD_ORDER_8]
            errs = [max(0.0, float(s_sub.loc[m, f"{col}_ci95_high"] - s_sub.loc[m, f"{col}_mean"])) for m in METHOD_ORDER_8]
            ymax = max(ymax, max(m + e for m, e in zip(means, errs)))
            ax.bar(x + (ki - 1) * w, means, width=w, yerr=errs, capsize=2.0,
                   color=k_cols[ki], alpha=0.88, edgecolor="#222", lw=0.5, label=f"K={k}")
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_SHORT[m] for m in METHOD_ORDER_8], rotation=22, ha="right")
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, ymax * 1.2)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=True)
    fig.suptitle(title, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save_dual_figure(fig, plots_dir, stem)


def plot_fig11_neighbor_recall(summary_df: pd.DataFrame, plots_dir: Path) -> None:
    _plot_8methods_topk(
        summary_df,
        prefix="recall",
        ylabel="Top-K Recall vs Oracle (↑)",
        title="Eight Metric Methods: Neighbor Recall@10/30/50 (n=10 Seeds, 95% t-CI; Oracle* = 1.0)",
        stem="fig11_neighbor_recall",
        plots_dir=plots_dir,
    )


def plot_fig12_neighbor_jaccard(summary_df: pd.DataFrame, plots_dir: Path) -> None:
    _plot_8methods_topk(
        summary_df,
        prefix="jaccard",
        ylabel="Top-K Jaccard vs Oracle (↑)",
        title="Eight Metric Methods: Neighbor Jaccard@10/30/50 (n=10 Seeds, 95% t-CI; Oracle* = 1.0)",
        stem="fig12_neighbor_jaccard",
        plots_dir=plots_dir,
    )


def plot_fig13_local_sw2(summary_df: pd.DataFrame, per_seed_df: pd.DataFrame, plots_dir: Path) -> None:
    _plot_8methods_bar_2x2(
        summary_df,
        per_seed_df,
        metric="local_sw2",
        ylabel="Local Analytic SW2 (↓)",
        title="Local Conditional Distribution Analytic SW2 Across Eight Methods + Oracle* (n=10 Seeds, 95% t-CI)",
        stem="fig13_local_sw2",
        plots_dir=plots_dir,
        include_oracle=True,
    )


def plot_fig14_local_variogram(summary_df: pd.DataFrame, per_seed_df: pd.DataFrame, plots_dir: Path) -> None:
    _plot_8methods_bar_2x2(
        summary_df,
        per_seed_df,
        metric="local_variogram_score",
        ylabel="Local Variogram Discrepancy (↓)",
        title="Local Temporal Dependence Error (Analytic Variogram Discrepancy, n=10 Seeds, 95% t-CI)",
        stem="fig14_local_variogram",
        plots_dir=plots_dir,
        include_oracle=True,
    )


def plot_fig15_local_tail_error(summary_df: pd.DataFrame, per_seed_df: pd.DataFrame, plots_dir: Path) -> None:
    _plot_8methods_bar_2x2(
        summary_df,
        per_seed_df,
        metric="local_tail_crps",
        ylabel="Local TWCRPS Excess (↓)",
        title="Local Tail Distribution Error (Analytic TWCRPS Excess, n=10 Seeds, 95% t-CI)",
        stem="fig15_local_tail_error",
        plots_dir=plots_dir,
        include_oracle=True,
    )


def plot_fig16_matched_neff(summary_df: pd.DataFrame, plots_dir: Path) -> None:
    methods = METHOD_ORDER_8 + ["posterior_oracle"]
    x = np.arange(len(methods))
    w = 0.27
    modes = [
        ("local_sw2", "Val-selected tau", "#c44e52"),
        ("local_sw2_neff100", "Matched N_eff=100", "#4c72b0"),
        ("local_sw2_neff300", "Matched N_eff=300", "#55a868"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6))
    for ax, sc in zip(axes.flat, SCENARIO_ORDER):
        s_sub = summary_df[summary_df["scenario"] == sc].set_index("method")
        for mi, (col, lbl, color) in enumerate(modes):
            means = [float(s_sub.loc[m, f"{col}_mean"]) for m in methods]
            errs = [max(0.0, float(s_sub.loc[m, f"{col}_ci95_high"] - s_sub.loc[m, f"{col}_mean"])) for m in methods]
            ax.bar(x + (mi - 1) * w, means, width=w, yerr=errs, capsize=2.0,
                   color=color, alpha=0.86, edgecolor="#222", lw=0.5, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_SHORT[m] for m in methods], rotation=22, ha="right")
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel("Local Analytic SW2 (↓)")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=True)
    fig.suptitle("Matched-ESS Controlled Evaluation (Val-Selected tau vs N_eff=100, 300; n=10 Seeds)", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save_dual_figure(fig, plots_dir, "fig16_matched_neff")


def plot_fig17_seed_stability(per_seed_df: pd.DataFrame, plots_dir: Path) -> None:
    focus = ["mse_metric", "es_metric", "vs_metric", "tw_metric", "fcdm", "posterior_oracle"]
    seeds = sorted(per_seed_df["seed"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.4))
    for ax, sc in zip(axes.flat, SCENARIO_ORDER):
        sub = per_seed_df[per_seed_df["scenario"] == sc]
        for m in focus:
            d = sub[sub["method"] == m].sort_values("seed")
            ls = "--" if m == "posterior_oracle" else "-"
            ax.plot(d["seed"], d["local_sw2"], marker="o", lw=1.7, ls=ls,
                    color=METHOD_COLORS[m], label=METHOD_SHORT[m])
        d_f = sub[sub["method"] == "fcdm"].sort_values("seed")["local_sw2"].values
        d_e = sub[sub["method"] == "es_metric"].sort_values("seed")["local_sw2"].values
        wins = int(np.sum(d_f < d_e))
        ax.set_title(f"{SCENARIO_LABELS[sc]} (FCDM < ES in {wins}/{len(seeds)} seeds)")
        ax.set_xlabel("Random Seed")
        ax.set_ylabel("Local Analytic SW2 (↓)")
        ax.set_xticks(seeds)
        ax.set_xticklabels([str(s) for s in seeds], rotation=30, ha="right")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=6, frameon=True)
    fig.suptitle("Multi-Seed Stability of Local Analytic SW2 Across Seeds 2036-2045", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save_dual_figure(fig, plots_dir, "fig17_seed_stability")


def plot_fig18_sample_efficiency(se_sum_df: pd.DataFrame, plots_dir: Path) -> None:
    focus = ["euclidean", "mse_metric", "es_metric", "vs_metric", "tw_metric", "fcdm", "posterior_oracle"]
    ref_sizes = sorted(se_sum_df["n_ref"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.4))
    for ax, sc in zip(axes.flat, SCENARIO_ORDER):
        sub = se_sum_df[se_sum_df["scenario"] == sc]
        for m in focus:
            d = sub[sub["method"] == m].sort_values("n_ref")
            if d.empty:
                continue
            ls = "--" if m == "posterior_oracle" else "-"
            ax.errorbar(d["n_ref"], d["local_sw2_mean"], yerr=d["local_sw2_std"], marker="o", lw=1.8,
                        capsize=2.5, ls=ls, color=METHOD_COLORS[m], label=METHOD_SHORT[m])
        ax.set_xscale("log", base=2)
        ax.set_xticks(ref_sizes)
        ax.set_xticklabels([str(n) for n in ref_sizes])
        ax.set_xlabel("Reference Library Size N_ref")
        ax.set_ylabel("Local Analytic SW2 (↓)")
        ax.set_title(SCENARIO_LABELS[sc])

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=7, frameon=True)
    fig.suptitle("Sample Efficiency: Local Analytic SW2 vs Reference Library Size N_ref (n=10 Seeds, Mean ± SD)", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save_dual_figure(fig, plots_dir, "fig18_sample_efficiency")


def generate_all_18_figures(out_dir: Path) -> int:
    setup_publication_style()
    plots_dir = out_dir / "plots"
    oracle_dir = out_dir / "oracle"
    diag_dir = out_dir / "score_diagnostics"
    eval_dir = out_dir / "metric_evaluation"
    stat_dir = out_dir / "statistics"
    se_dir = out_dir / "sample_efficiency"

    diag_sum = pd.read_csv(diag_dir / "oracle_score_diagnostics_summary.csv")
    diag_seed = pd.read_csv(diag_dir / "oracle_score_diagnostics_per_seed.csv")
    lag_df = pd.read_csv(diag_dir / "variogram_lag_analysis.csv")
    quant_df = pd.read_csv(diag_dir / "tail_quantile_analysis.csv")
    kappa_df = pd.read_csv(diag_dir / "twcrps_kappa_sensitivity.csv")
    es_conv_df = pd.read_csv(oracle_dir / "es_qmc_convergence.csv")
    corr_df = pd.read_csv(diag_dir / "score_correlation_matrix.csv")

    summary_df = pd.read_csv(stat_dir / "metric_summary.csv")
    per_seed_df = pd.read_csv(eval_dir / "eval_per_seed.csv")
    se_sum_df = pd.read_csv(se_dir / "sample_efficiency_summary.csv")

    plot_fig01_to_fig04_score_sensitivity(diag_sum, diag_seed, plots_dir)
    plot_fig05_variogram_lag_analysis(lag_df, plots_dir)
    plot_fig06_tail_quantile_analysis(quant_df, kappa_df, plots_dir)
    plot_fig07_es_qmc_convergence(es_conv_df, plots_dir)
    plot_fig08_oracle_score_correlation(corr_df, plots_dir)
    plot_fig09_score_complementarity(diag_sum, plots_dir)
    plot_fig10_metric_spearman(summary_df, per_seed_df, plots_dir)
    plot_fig11_neighbor_recall(summary_df, plots_dir)
    plot_fig12_neighbor_jaccard(summary_df, plots_dir)
    plot_fig13_local_sw2(summary_df, per_seed_df, plots_dir)
    plot_fig14_local_variogram(summary_df, per_seed_df, plots_dir)
    plot_fig15_local_tail_error(summary_df, per_seed_df, plots_dir)
    plot_fig16_matched_neff(summary_df, plots_dir)
    plot_fig17_seed_stability(per_seed_df, plots_dir)
    plot_fig18_sample_efficiency(se_sum_df, plots_dir)

    return len(list(plots_dir.glob("*.png")))
