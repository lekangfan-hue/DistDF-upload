"""Publication-grade 18-figure plotting suite (PNG + PDF + CSV data) for DCLF-MVP-1.4 (Section 12)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCENARIO_ORDER = [
    "scenario_a_mean",
    "scenario_b_variance",
    "scenario_c_correlation",
    "scenario_d_tails",
]
SCENARIO_LABELS = {
    "scenario_a_mean": "A: Mean Shift",
    "scenario_b_variance": "B: Variance Shift",
    "scenario_c_correlation": "C: Time Correlation",
    "scenario_d_tails": "D: Non-Gaussian Tails",
}
SCORE_ORDER = ["es", "vs", "qs", "tw"]
SCORE_LABELS = {"es": "ES", "vs": "VS", "qs": "QS", "tw": "TWCRPS"}
SCORE_COLORS = {
    "es": "#1f77b4",
    "vs": "#d62728",
    "qs": "#2ca02c",
    "tw": "#9467bd",
}
FUSION_COLORS = {
    "F0_es_only": "#1f77b4",
    "F1_equal_3": "#7f7f7f",
    "F2_equal_4": "#bcbd22",
    "F3_global_oracle_ub": "#17becf",
    "F4_reliability_feasible": "#ff7f0e",
    "F4_reliability_oracle_ub": "#e377c2",
    "F5_covariance_feasible": "#2ca02c",
    "F5_covariance_oracle_ub": "#8c564b",
    "F5_covariance_bias_corr": "#d62728",
}
FUSION_SHORT = {
    "F0_es_only": "F0: ES-only",
    "F1_equal_3": "F1: Equal-3",
    "F2_equal_4": "F2: Equal-4",
    "F3_global_oracle_ub": "F3: Global (UB*)",
    "F4_reliability_feasible": "F4: Rel (Feas)",
    "F4_reliability_oracle_ub": "F4: Rel (UB*)",
    "F5_covariance_feasible": "F5: Cov (Feas)",
    "F5_covariance_oracle_ub": "F5: Cov (UB*)",
    "F5_covariance_bias_corr": "F5: Cov+BC",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig_and_data(fig: plt.Figure, plots_dir: Path, stem: str, df: pd.DataFrame) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plots_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(plots_dir / f"{stem}.pdf", bbox_inches="tight")
    df.to_csv(plots_dir / f"{stem}_data.csv", index=False)
    plt.close(fig)


def _plot_4panel_metric_vs_n(
    fs_te: pd.DataFrame,
    y_col: str,
    ci_lo_col: str,
    ci_hi_col: str,
    ylabel: str,
    title: str,
    plots_dir: Path,
    stem: str,
    logy: bool = False,
    unbiased_only: bool = True,
    hline: float | None = None,
) -> None:
    sub_all = fs_te[fs_te["n"] >= 2].copy() if unbiased_only else fs_te.copy()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    axes_flat = axes.ravel()
    for ax, sc in zip(axes_flat, SCENARIO_ORDER):
        sub = sub_all[sub_all["scenario"] == sc]
        for s in SCORE_ORDER:
            g = sub[sub["score"] == s].sort_values("n")
            yv = g[y_col].values
            if np.all(~np.isfinite(yv)):
                continue
            x = g["n"].values
            c = SCORE_COLORS[s]
            ax.plot(x, yv, marker="o", lw=1.8, ms=4.5, color=c, label=SCORE_LABELS[s])
            if ci_lo_col in g.columns and ci_hi_col in g.columns:
                lo = g[ci_lo_col].values
                hi = g[ci_hi_col].values
                if logy:
                    lo = np.maximum(lo, 1e-12)
                    hi = np.maximum(hi, 1e-12)
                ax.fill_between(x, lo, hi, color=c, alpha=0.14)
        ax.set_xscale("log", base=2)
        if logy:
            ax.set_yscale("log")
        if hline is not None:
            ax.axhline(hline, color="black", ls="--", lw=1.0, alpha=0.6)
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel(ylabel)
        ax.set_xticks([2, 4, 8, 16, 32, 64, 128, 256])
        ax.set_xticklabels(["2", "4", "8", "16", "32", "64", "128", "256"])
        ax.legend(loc="best", frameon=True, framealpha=0.85)
    for ax in axes[1]:
        ax.set_xlabel("Future sample size n (log2 scale)")
    fig.suptitle(title, y=0.99, fontsize=13, fontweight="bold")
    fig.tight_layout()
    keep_cols = [c for c in ["scenario", "score", "n", y_col, ci_lo_col, ci_hi_col] if c in sub_all.columns]
    _save_fig_and_data(fig, plots_dir, stem, sub_all[keep_cols])


def generate_all_18_figures(mod_root: Path) -> List[str]:
    """Generate all 18 required figures (PNG, PDF, CSV) into outputs/plots/."""
    _configure_style()
    out_dir = mod_root / "outputs"
    plots_dir = out_dir / "plots"

    fs_sum = pd.read_csv(out_dir / "finite_sample" / "finite_sample_summary.csv")
    fs_te = fs_sum[fs_sum["eval_split"] == "test_random"].copy()
    aux_sum = pd.read_csv(out_dir / "finite_sample" / "finite_sample_aux_summary.csv")
    corr_df = pd.read_csv(out_dir / "error_covariance" / "error_correlations.csv")
    eig_df = pd.read_csv(out_dir / "error_covariance" / "error_covariance_eigenvalues.csv")
    fus_sum = pd.read_csv(out_dir / "fusion" / "fusion_summary.csv")
    fus_te = fus_sum[fus_sum["eval_split"] == "test_random"].copy()
    sc_scores = pd.read_csv(out_dir / "statistics" / "sample_complexity_scores.csv")

    generated: List[str] = []

    # Fig 01: Bias vs sample size (showing absolute bias for clean scale + zero reference)
    _plot_4panel_metric_vs_n(
        fs_te, "bias_mean_mean", "bias_mean_ci95_low", "bias_mean_ci95_high",
        "Mean Bias (Est - Oracle)", "Fig 01: Finite-Sample Bias vs Sample Size (n >= 2, 10 Seeds)",
        plots_dir, "fig01_bias_vs_sample_size", logy=False, unbiased_only=True, hline=0.0,
    )
    generated.append("fig01_bias_vs_sample_size")

    # Fig 02: Variance vs sample size (log-log)
    _plot_4panel_metric_vs_n(
        fs_te, "var_mean_mean", "var_mean_ci95_low", "var_mean_ci95_high",
        "Within-Pair Replicate Variance", "Fig 02: Finite-Sample Variance vs Sample Size (n >= 2)",
        plots_dir, "fig02_variance_vs_sample_size", logy=True, unbiased_only=True,
    )
    generated.append("fig02_variance_vs_sample_size")

    # Fig 03: RMSE vs sample size (log-log)
    _plot_4panel_metric_vs_n(
        fs_te, "rmse_global_mean", "rmse_global_ci95_low", "rmse_global_ci95_high",
        "Global RMSE (Native Score Units)", "Fig 03: Finite-Sample RMSE vs Sample Size (n >= 2)",
        plots_dir, "fig03_rmse_vs_sample_size", logy=True, unbiased_only=True,
    )
    generated.append("fig03_rmse_vs_sample_size")

    # Fig 04: Relative RMSE vs sample size (with 10% engineering threshold)
    _plot_4panel_metric_vs_n(
        fs_te, "rrmse_global_mean", "rrmse_global_ci95_low", "rrmse_global_ci95_high",
        "Relative RMSE (RMSE / Mean|Oracle|)", "Fig 04: Relative RMSE vs Sample Size (10% Threshold Dashed)",
        plots_dir, "fig04_relative_rmse_vs_sample_size", logy=True, unbiased_only=True, hline=0.10,
    )
    generated.append("fig04_relative_rmse_vs_sample_size")

    # Fig 05: Spearman vs sample size (against SW2 Oracle, 0.90 threshold)
    _plot_4panel_metric_vs_n(
        fs_te, "sw2_spearman_mean_mean", "sw2_spearman_mean_ci95_low", "sw2_spearman_mean_ci95_high",
        "Spearman vs Analytic Oracle SW2", "Fig 05: Distance Ranking Spearman (vs Oracle SW2) vs Sample Size",
        plots_dir, "fig05_spearman_vs_sample_size", logy=False, unbiased_only=True, hline=0.90,
    )
    generated.append("fig05_spearman_vs_sample_size")

    # Fig 06: Pairwise Ranking Accuracy vs sample size
    _plot_4panel_metric_vs_n(
        fs_te, "sw2_pairwise_acc_mean_mean", "sw2_pairwise_acc_mean_ci95_low", "sw2_pairwise_acc_mean_ci95_high",
        "Pairwise Ranking Accuracy (vs SW2)", "Fig 06: Pairwise Ranking Accuracy vs Sample Size",
        plots_dir, "fig06_ranking_accuracy_vs_sample_size", logy=False, unbiased_only=True, hline=0.50,
    )
    generated.append("fig06_ranking_accuracy_vs_sample_size")

    # Fig 07: ES error analysis (U-stat vs biased V-stat RMSE & negative fraction)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    es_rows = []
    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        g_u = fs_te[(fs_te["scenario"] == sc) & (fs_te["score"] == "es") & (fs_te["n"] >= 2)].sort_values("n")
        g_v = aux_sum[(aux_sum["scenario"] == sc) & (aux_sum["group"] == "es_vstat_biased") & (aux_sum["n"] >= 2)].sort_values("n")
        ax.plot(g_u["n"], g_u["rmse_global_mean"], "-o", color="#1f77b4", label="ES U-stat RMSE (unbiased)")
        ax.plot(g_v["n"], g_v["rmse_global"], "--s", color="#d62728", label="ES V-stat RMSE (biased)")
        ax.plot(g_u["n"], np.abs(g_u["bias_mean_mean"]), ":^", color="#1f77b4", alpha=0.8, label="|U-stat Bias|")
        ax.plot(g_v["n"], np.abs(g_v["bias_mean"]), ":v", color="#d62728", alpha=0.8, label="|V-stat Bias|")
        ax2 = ax.twinx()
        ax2.plot(g_u["n"], g_u["neg_fraction_mean"], "-.", color="#7f7f7f", alpha=0.7, label="Neg frac (right)")
        ax2.set_ylabel("Negative U-stat Fraction", color="#555555")
        ax2.set_ylim(0.0, 0.55)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel("Error (log scale)")
        ax.legend(loc="lower left", fontsize=7.5)
        for n_v, u_r, v_r, nf in zip(g_u["n"], g_u["rmse_global_mean"], g_v["rmse_global"], g_u["neg_fraction_mean"]):
            es_rows.append({"scenario": sc, "n": int(n_v), "es_ustat_rmse": float(u_r), "es_vstat_rmse": float(v_r), "neg_fraction": float(nf)})
    for ax in axes[1]:
        ax.set_xlabel("Sample size n")
    fig.suptitle("Fig 07: Energy Score (ES) U-Statistic vs Biased V-Statistic Error Analysis", y=0.99, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig_and_data(fig, plots_dir, "fig07_es_error_analysis", pd.DataFrame(es_rows))
    generated.append("fig07_es_error_analysis")

    # Fig 08: VS error analysis (Unbiased vs V-stat + per-lag RRMSE/RMSE)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    vs_rows = []
    lag_groups = ["vs_lag_1", "vs_lag_2", "vs_lag_4", "vs_lag_8", "vs_lag_16", "vs_with_cross_var", "vs_vstat_biased"]
    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        g_u = fs_te[(fs_te["scenario"] == sc) & (fs_te["score"] == "vs") & (fs_te["n"] >= 2)].sort_values("n")
        ax.plot(g_u["n"], g_u["rmse_global_mean"], "-o", lw=2.2, color="black", label="VS Unbiased (All Lags)")
        for lg in lag_groups:
            gl = aux_sum[(aux_sum["scenario"] == sc) & (aux_sum["group"] == lg) & (aux_sum["n"] >= 2)].sort_values("n")
            if len(gl) == 0:
                continue
            ls = "--" if "vstat" in lg else "-"
            ax.plot(gl["n"], gl["rmse_global"], ls=ls, marker=".", lw=1.3, label=lg.replace("vs_", ""))
            for n_v, r_v in zip(gl["n"], gl["rmse_global"]):
                vs_rows.append({"scenario": sc, "group": lg, "n": int(n_v), "rmse_global": float(r_v)})
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel("RMSE (log scale)")
        ax.legend(loc="best", fontsize=7.5, ncol=2)
    for ax in axes[1]:
        ax.set_xlabel("Sample size n")
    fig.suptitle("Fig 08: Variogram Score (VS) Unbiased vs V-Stat & Per-Lag Error Analysis", y=0.99, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig_and_data(fig, plots_dir, "fig08_vs_error_analysis", pd.DataFrame(vs_rows))
    generated.append("fig08_vs_error_analysis")

    # Fig 09: QS error analysis (per-tau RMSE across tau in {0.01..0.99})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    qs_groups = ["qs_tau_0.01", "qs_tau_0.05", "qs_tau_0.10", "qs_tau_0.50", "qs_tau_0.90", "qs_tau_0.95", "qs_tau_0.99"]
    qs_rows = []
    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        for qg in qs_groups:
            gq = aux_sum[(aux_sum["scenario"] == sc) & (aux_sum["group"] == qg) & (aux_sum["n"] >= 2)].sort_values("n")
            if len(gq) == 0:
                continue
            ls = ":" if ("0.01" in qg or "0.99" in qg) else "-"
            ax.plot(gq["n"], gq["rmse_global"], ls=ls, marker="o", ms=3.5, lw=1.4, label=qg.replace("qs_", ""))
            for n_v, r_v in zip(gq["n"], gq["rmse_global"]):
                qs_rows.append({"scenario": sc, "group": qg, "n": int(n_v), "rmse_global": float(r_v)})
        ax.axvline(256, color="red", ls="--", lw=0.9, alpha=0.5, label="n_fit>=200 (0.01/0.99)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel("RMSE (log scale)")
        ax.legend(loc="best", fontsize=7.5, ncol=2)
    for ax in axes[1]:
        ax.set_xlabel("Sample size n")
    fig.suptitle("Fig 09: Quantile Score (QS) Per-Quantile Cross-Fitted Error Analysis", y=0.99, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig_and_data(fig, plots_dir, "fig09_qs_error_analysis", pd.DataFrame(qs_rows))
    generated.append("fig09_qs_error_analysis")

    # Fig 10: TWCRPS error analysis (lower / body / upper + kappa in {1, 2, 4, 8})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    tw_groups = ["tw_lower", "tw_body", "tw_upper", "tw_kappa_1", "tw_kappa_2", "tw_kappa_4", "tw_kappa_8"]
    tw_rows = []
    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        for tg in tw_groups:
            gt = aux_sum[(aux_sum["scenario"] == sc) & (aux_sum["group"] == tg) & (aux_sum["n"] >= 2)].sort_values("n")
            if len(gt) == 0:
                continue
            ls = "--" if "kappa" in tg else "-"
            ax.plot(gt["n"], gt["rmse_global"], ls=ls, marker="o", ms=3.5, lw=1.4, label=tg)
            for n_v, r_v in zip(gt["n"], gt["rmse_global"]):
                tw_rows.append({"scenario": sc, "group": tg, "n": int(n_v), "rmse_global": float(r_v)})
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel("RMSE (log scale)")
        ax.legend(loc="best", fontsize=7.5, ncol=2)
    for ax in axes[1]:
        ax.set_xlabel("Sample size n")
    fig.suptitle("Fig 10: TWCRPS Regional (Lower/Body/Upper) & Kappa Sensitivity Error Analysis", y=0.99, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig_and_data(fig, plots_dir, "fig10_twcrps_error_analysis", pd.DataFrame(tw_rows))
    generated.append("fig10_twcrps_error_analysis")

    # Fig 11: Conditional error correlation heatmaps at n=64 across A/B/C/D
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5))
    c64 = corr_df[corr_df["n"] == 64].copy()
    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        sub = c64[c64["scenario"] == sc]
        mat = np.zeros((4, 4), dtype=np.float64)
        for i, s1 in enumerate(SCORE_ORDER):
            for j, s2 in enumerate(SCORE_ORDER):
                mat[i, j] = float(sub[(sub["score_i"] == s1) & (sub["score_j"] == s2)]["pearson_cond_mean"].iloc[0])
        im = ax.imshow(mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels([SCORE_LABELS[s] for s in SCORE_ORDER])
        ax.set_yticklabels([SCORE_LABELS[s] for s in SCORE_ORDER])
        ax.grid(False)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{mat[i,j]:+.2f}", ha="center", va="center", color="white" if abs(mat[i,j]) > 0.55 else "black", fontsize=9.5, fontweight="bold")
        ax.set_title(SCENARIO_LABELS[sc])
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Conditional Sampling Error Pearson r")
    fig.suptitle("Fig 11: Conditional Sampling Error Correlation Heatmaps (n = 64, 10 Seeds)", y=0.99, fontsize=12.5, fontweight="bold")
    _save_fig_and_data(fig, plots_dir, "fig11_error_correlation_heatmap", c64)
    generated.append("fig11_error_correlation_heatmap")

    # Fig 12: Error covariance eigenvalues & effective rank vs sample size
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    eig_u = eig_df[eig_df["n"] >= 2].copy()
    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        sub = eig_u[eig_u["scenario"] == sc]
        for rk in (1, 2, 3, 4):
            g = sub[sub["eig_rank"] == rk].sort_values("n")
            ax.plot(g["n"], g["eig_norm_var_share"], "-o", lw=1.6, ms=4, label=f"lambda_{rk} share")
        ax2 = ax.twinx()
        g1 = sub[sub["eig_rank"] == 1].sort_values("n")
        ax2.plot(g1["n"], g1["effective_rank_mean"], "--s", color="black", lw=1.5, label="Effective rank (right)")
        ax2.set_ylabel("Effective Rank", color="black")
        ax2.set_ylim(1.0, 4.1)
        ax.set_xscale("log", base=2)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel("Eigenvalue Variance Share")
        ax.legend(loc="center right", fontsize=7.8)
    for ax in axes[1]:
        ax.set_xlabel("Sample size n")
    fig.suptitle("Fig 12: Normalized Error Covariance Eigenvalue Spectrum & Effective Rank", y=0.99, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig_and_data(fig, plots_dir, "fig12_error_covariance_eigenvalues", eig_u)
    generated.append("fig12_error_covariance_eigenvalues")

    # Fig 13: Fusion weight comparison across methods at n=64 (stacked bar per scenario)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharey=True)
    f64 = fus_te[fus_te["n"] == 64].copy()
    m_order = [
        "F0_es_only", "F1_equal_3", "F2_equal_4", "F3_global_oracle_ub",
        "F4_reliability_feasible", "F4_reliability_oracle_ub",
        "F5_covariance_feasible", "F5_covariance_oracle_ub", "F5_covariance_bias_corr",
    ]
    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        sub = f64[f64["scenario"] == sc].set_index("method").reindex(m_order)
        x = np.arange(len(m_order))
        bottom = np.zeros(len(m_order))
        for s in SCORE_ORDER:
            vals = sub[f"w_{s}_mean"].values
            ax.bar(x, vals, bottom=bottom, color=SCORE_COLORS[s], label=SCORE_LABELS[s], width=0.68)
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels([FUSION_SHORT[m] for m in m_order], rotation=35, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel("Simplex Weight")
    axes[0, 0].legend(loc="upper right", ncol=4, fontsize=8.5)
    fig.suptitle("Fig 13: Fusion Weight Allocation Across Strategies at n = 64 (10-Seed Mean)", y=0.99, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig_and_data(fig, plots_dir, "fig13_fusion_weight_comparison", f64[["scenario", "method", "n", "w_es_mean", "w_vs_mean", "w_qs_mean", "w_tw_mean"]])
    generated.append("fig13_fusion_weight_comparison")

    # Fig 14: Fusion SW2 RMSE comparison vs n
    key_fus = [
        "F0_es_only", "F1_equal_3", "F2_equal_4", "F3_global_oracle_ub",
        "F4_reliability_feasible", "F5_covariance_feasible", "F5_covariance_oracle_ub", "F5_covariance_bias_corr",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), sharex=True)
    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        sub = fus_te[fus_te["scenario"] == sc]
        for m in key_fus:
            g = sub[sub["method"] == m].sort_values("n")
            ls = "--" if "ub" in m else "-"
            ax.plot(g["n"], g["sw2_rmse_global_mean"], ls=ls, marker="o", ms=3.5, lw=1.6, color=FUSION_COLORS[m], label=FUSION_SHORT[m])
        ax.set_xscale("log", base=2)
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel("RMSE vs Norm Oracle SW2")
        ax.legend(loc="best", fontsize=7.3, ncol=2)
    for ax in axes[1]:
        ax.set_xlabel("Sample size n")
    fig.suptitle("Fig 14: Adaptive & Fixed Fusion RMSE Comparison (vs Oracle SW2)", y=0.99, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig_and_data(fig, plots_dir, "fig14_fusion_rmse_comparison", fus_te[["scenario", "method", "n", "sw2_rmse_global_mean", "sw2_rmse_global_ci95_low", "sw2_rmse_global_ci95_high"]])
    generated.append("fig14_fusion_rmse_comparison")

    # Fig 15: Fusion Ranking (Spearman vs SW2) comparison vs n
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), sharex=True)
    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        sub = fus_te[fus_te["scenario"] == sc]
        for m in key_fus:
            g = sub[sub["method"] == m].sort_values("n")
            ls = "--" if "ub" in m else "-"
            ax.plot(g["n"], g["sw2_spearman_mean"], ls=ls, marker="o", ms=3.5, lw=1.6, color=FUSION_COLORS[m], label=FUSION_SHORT[m])
        ax.set_xscale("log", base=2)
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel("Spearman vs Oracle SW2")
        ax.legend(loc="best", fontsize=7.3, ncol=2)
    for ax in axes[1]:
        ax.set_xlabel("Sample size n")
    fig.suptitle("Fig 15: Adaptive & Fixed Fusion Distance Ranking Spearman (vs Oracle SW2)", y=0.99, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig_and_data(fig, plots_dir, "fig15_fusion_ranking_comparison", fus_te[["scenario", "method", "n", "sw2_spearman_mean", "sw2_spearman_ci95_low", "sw2_spearman_ci95_high", "sw2_recall_at_30_mean"]])
    generated.append("fig15_fusion_ranking_comparison")

    # Fig 16: Scenario-adaptive weight trajectories vs sample size n (F5_covariance_feasible vs F4_reliability_feasible)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True, sharey=True)
    f5_sub = fus_te[fus_te["method"] == "F5_covariance_feasible"].copy()
    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        g = f5_sub[f5_sub["scenario"] == sc].sort_values("n")
        for s in SCORE_ORDER:
            ax.plot(g["n"], g[f"w_{s}_mean"], marker="o", lw=1.8, color=SCORE_COLORS[s], label=SCORE_LABELS[s])
            ax.fill_between(
                g["n"],
                np.clip(g[f"w_{s}_mean"] - g[f"w_{s}_std"], 0.0, 1.0),
                np.clip(g[f"w_{s}_mean"] + g[f"w_{s}_std"], 0.0, 1.0),
                color=SCORE_COLORS[s],
                alpha=0.14,
            )
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel("F5 Feasible Weight (mean +/- std)")
        ax.legend(loc="best", ncol=2, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Sample size n")
    fig.suptitle("Fig 16: Scenario-Adaptive Weights of Deployable F5 Covariance-Aware Fusion vs n", y=0.99, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig_and_data(fig, plots_dir, "fig16_scenario_adaptive_weights", f5_sub[["scenario", "n", "w_es_mean", "w_es_std", "w_vs_mean", "w_vs_std", "w_qs_mean", "w_qs_std", "w_tw_mean", "w_tw_std"]])
    generated.append("fig16_scenario_adaptive_weights")

    # Fig 17: Sample complexity comparison (RRMSE <= 10% and Spearman >= 0.90 required n)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x_sc = np.arange(len(SCENARIO_ORDER))
    width = 0.19
    for panel_idx, (col, title_p) in enumerate(
        [
            ("n_required_rrmse_interp", "Required n for RRMSE <= 10% (Cap=512 if >256)"),
            ("sw2_n_required_spearman_interp", "Required n for SW2 Spearman >= 0.90 (Cap=512 if >256)"),
        ]
    ):
        ax = axes[panel_idx]
        for si, s in enumerate(SCORE_ORDER):
            vals = []
            not_reached = []
            for sc in SCENARIO_ORDER:
                row = sc_scores[(sc_scores["scenario"] == sc) & (sc_scores["score"] == s)].iloc[0]
                v = row[col]
                if np.isfinite(v):
                    vals.append(float(v))
                    not_reached.append(False)
                else:
                    vals.append(512.0)
                    not_reached.append(True)
            bars = ax.bar(x_sc + (si - 1.5) * width, vals, width=width, color=SCORE_COLORS[s], label=SCORE_LABELS[s], alpha=0.88)
            for b, nr in zip(bars, not_reached):
                if nr:
                    b.set_hatch("//")
                    b.set_alpha(0.35)
                    ax.text(b.get_x() + b.get_width() / 2.0, 525, ">256", ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_yscale("log", base=2)
        ax.set_ylim(1.5, 1100)
        ax.axhline(256, color="red", ls="--", lw=1.0, alpha=0.6)
        ax.set_xticks(x_sc)
        ax.set_xticklabels([SCENARIO_LABELS[sc] for sc in SCENARIO_ORDER], rotation=15, ha="right")
        ax.set_ylabel("Sample Size n (log2)")
        ax.set_title(title_p)
        ax.legend(loc="upper left", ncol=4, fontsize=8)
    fig.suptitle("Fig 17: Finite-Sample Complexity Threshold Comparison Across Four Proper Scores", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig_and_data(fig, plots_dir, "fig17_sample_complexity", sc_scores)
    generated.append("fig17_sample_complexity")

    # Fig 18: Estimator convergence rates (normalized RMSE(n)/RMSE(2) vs O(n^-0.5) theory line)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True, sharey=True)
    conv_rows = []
    n_ref = np.array([2, 4, 8, 16, 32, 64, 128, 256], dtype=np.float64)
    for ax, sc in zip(axes.ravel(), SCENARIO_ORDER):
        sub = fs_te[(fs_te["scenario"] == sc) & (fs_te["n"] >= 2)]
        for s in SCORE_ORDER:
            g = sub[sub["score"] == s].sort_values("n")
            base = float(g["rmse_global_mean"].iloc[0])
            norm_rmse = g["rmse_global_mean"].values / max(base, 1e-15)
            alpha_v = float(sc_scores[(sc_scores["scenario"] == sc) & (sc_scores["score"] == s)]["rmse_convergence_alpha"].iloc[0])
            ax.plot(g["n"], norm_rmse, marker="o", lw=1.7, ms=4, color=SCORE_COLORS[s], label=f"{SCORE_LABELS[s]} (alpha={alpha_v:.2f})")
            for nv, nr in zip(g["n"], norm_rmse):
                conv_rows.append({"scenario": sc, "score": s, "n": int(nv), "rmse_rel_to_n2": float(nr), "alpha": alpha_v})
        ax.plot(n_ref, (n_ref / 2.0) ** (-0.5), "k--", lw=1.3, label="Theory O(n^-0.5)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(SCENARIO_LABELS[sc])
        ax.set_ylabel("RMSE(n) / RMSE(2)")
        ax.legend(loc="lower left", fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Sample size n")
    fig.suptitle("Fig 18: Normalized Estimator RMSE Convergence Rates vs O(n^-0.5) Reference", y=0.99, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    _save_fig_and_data(fig, plots_dir, "fig18_estimator_convergence", pd.DataFrame(conv_rows))
    generated.append("fig18_estimator_convergence")

    return generated
