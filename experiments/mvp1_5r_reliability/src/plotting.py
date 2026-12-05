"""Publication-grade 12-Figure Generator (PNG + PDF) for DCLF-MVP-1.5R (Section 10)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

SCENARIO_LABELS = {
    "scenario_a_mean": "Scenario A (Mean)",
    "scenario_b_variance": "Scenario B (Variance)",
    "scenario_c_correlation": "Scenario C (Correlation)",
    "scenario_d_tails": "Scenario D (Heavy Tails)",
}

METHOD_COLORS = {
    "M0_euclidean": "#7f7f7f",
    "M1_stft": "#bcbd22",
    "M2_concat_euclidean": "#1f77b4",
    "M3_es_only": "#ff7f0e",
    "M4_vs_only": "#9467bd",
    "M5_es_vs": "#2ca02c",
    "M6_posterior_oracle": "#17becf",
    "M7_uniform": "#d62728",
}

METHOD_SHORT = {
    "M0_euclidean": "M0 Euclid",
    "M1_stft": "M1 STFT",
    "M2_concat_euclidean": "M2 Concat",
    "M3_es_only": "M3 ES-only",
    "M4_vs_only": "M4 VS-only",
    "M5_es_vs": "M5 ES+VS",
    "M6_posterior_oracle": "M6 Oracle",
    "M7_uniform": "M7 Uniform",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig01_research_framework(fig_dir: Path, verdict: Dict[str, Any]) -> None:
    """Figure 1: MVP-1.5R Overall Research & Reliability Verification Framework."""
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(
        6.0, 4.92,
        "DCLF-MVP-1.5R: Reliability Refinement of Single-Trajectory Local Conditional Distribution Learning",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1a252f",
    )

    boxes = [
        (0.3, 2.75, 2.0, 1.65, "#eaf2f8", "#2980b9",
         "Phase 0: Baseline Audit\n\n• 13/240 affected ckpts\n• 40 SHA256 fingerprints\n• Crossed Boot diagnosis\n• AST anti-leakage gate"),
        (2.65, 2.75, 2.0, 1.65, "#fef5e7", "#d35400",
         "Phase 1: Ckpt Repair\n\n• Fix init baseline bug\n• Retrain ONLY 13 runs\n• Preserve best_epoch=0\n• Zero Oracle leakage"),
        (5.0, 2.75, 2.1, 1.65, "#e8f8f5", "#16a085",
         "Phase 2: Streaming Oracle\n\n• Small-scale (2048,8192)\n• Full test (256->1024)\n• 3 indep. proj. seeds\n• Exact sq-mean pooling"),
        (7.45, 2.75, 2.05, 1.65, "#f4ecf7", "#8e44ad",
         "Phase 3: Cal-Only ESS\n\n• Expanded tau [0.025..25.6]\n• Global-Matched-N_eff\n• ESS-floor-constrained\n• ZERO Test/Oracle"),
        (9.85, 2.75, 1.9, 1.65, "#eafaf1", "#27ae60",
         "Phase 4-5: Eval & Stats\n\n• 4 deployment modes\n• Crossed Bootstrap CI\n• Exact sign-flip + Holm\n• H1-H5 -> Decision"),
    ]

    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.8, color="#1a252f")

    for x_start, x_end in [(2.38, 2.57), (4.73, 4.92), (7.18, 7.37), (9.58, 9.77)]:
        ax.annotate(
            "", xy=(x_end, 3.57), xytext=(x_start, 3.57),
            arrowprops=dict(arrowstyle="->", lw=1.8, color="#34495e"),
        )

    # Bottom governance & verdict banner
    dec = verdict.get("decision", "PENDING")
    dec_color = {"GO": "#1e8449", "CONDITIONAL GO": "#b7950b", "NO-GO": "#c0392b"}.get(dec, "#34495e")
    rect_b = mpatches.FancyBboxPatch(
        (0.3, 0.35), 11.45, 1.85, boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor="#f8f9f9", edgecolor=dec_color, linewidth=1.8,
    )
    ax.add_patch(rect_b)
    h1_p = verdict.get("H1", {}).get("passed", False)
    h2_p = verdict.get("H2", {}).get("passed", False)
    h4_m = verdict.get("H4", {}).get("matched_neff_100", {}).get("passed", False)
    h4_g = verdict.get("H4", {}).get("global_matched_r75", {}).get("passed", False)
    summary_txt = (
        f"Strict Scientific Governance & Objective Decision:  [{dec}]\n\n"
        f"• Anti-Leakage: ZERO Oracle in Training & Calibration | ZERO Test in tau/ESS selection | Fixed 10 seeds x 3 Reference Banks\n"
        f"• Core Outcomes:  H1 (High/Higher Oracle Scen C Gain) = {'PASS' if h1_p else 'FAIL'}   |   "
        f"H2 (Global ESS M5>M3) = {'PASS' if h2_p else 'FAIL'}   |   "
        f"H4 (A/B/D <=2% NI: Matched100={'PASS' if h4_m else 'FAIL'}, Global75={'PASS' if h4_g else 'FAIL'})\n"
        f"• Historical Code Protection: MVP-1 through MVP-1.5 strictly read-only; branch mvp1-5r-reliability isolated from main"
    )
    ax.text(6.02, 1.28, summary_txt, ha="center", va="center", fontsize=8.3, color="#1a252f")

    _save_fig(fig, fig_dir, "fig01_research_framework")


def plot_fig02_oracle_convergence(fig_dir: Path, ss_df: pd.DataFrame) -> None:
    """Figure 2: Oracle M/L Convergence Curves up to M=2048, L=8192 (+ Scenario D tail vs core)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    scenarios = ["scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails"]

    for ax, sc in zip(axes.flat, scenarios):
        sub = ss_df[ss_df["scenario"] == sc]
        if len(sub) == 0:
            ax.set_title(f"{SCENARIO_LABELS[sc]} (No Data)")
            continue
        ref_L = int(sub["ref_L"].max())
        ref_M = int(sub["ref_M"].max())

        # M sweep at ref_L for each projection seed + pooled
        m_sub = sub[sub["L"] == ref_L]
        for ps, grp in m_sub.groupby("projection_seed"):
            g = grp.sort_values("M")
            is_pool = str(ps) == "pooled_sq_mean"
            ax.plot(
                g["M"], 100.0 * g["sw2_rel_err"],
                marker="o" if is_pool else "s",
                linewidth=2.4 if is_pool else 1.2,
                linestyle="-" if is_pool else "--",
                alpha=1.0 if is_pool else 0.65,
                label=f"M-sweep (L={ref_L}, {ps})",
            )

        # L sweep at M=ref_M (pooled)
        l_sub = sub[(sub["M"] == ref_M) & (sub["projection_seed"] == "pooled_sq_mean")].sort_values("L")
        if len(l_sub) > 1:
            ax2 = ax.twinx()
            ax2.plot(
                l_sub["L"], 100.0 * l_sub["sw2_rel_err"],
                color="#c0392b", marker="^", linewidth=2.0, linestyle=":",
                label=f"L-sweep at M={ref_M} (right)",
            )
            ax2.set_ylabel("L-sweep SW2 Rel Err (%)", color="#c0392b", fontsize=8.5)
            ax2.tick_params(axis="y", labelcolor="#c0392b")

        ax.set_xscale("log", base=2)
        ax.set_title(SCENARIO_LABELS[sc], fontweight="bold")
        ax.set_xlabel("Projection Count M (log2)")
        ax.set_ylabel("SW2 Relative Frobenius Error (%)")
        ax.legend(loc="upper right", fontsize=6.8)

    fig.suptitle("Figure 2: High-Precision Streaming Oracle Convergence (Ref: M=2048, L=8192)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, fig_dir, "fig02_oracle_ml_convergence")


def plot_fig03_oracle_precision_sw2(fig_dir: Path, orc_bank_df: pd.DataFrame) -> None:
    """Figure 3: Local SW2 of ES-only vs ES+VS across Original/High/Higher Oracle precision."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    scenarios = ["scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails"]
    levels = ["original", "high", "higher"]
    lv_labels = ["Original\n(256,1024)", "High\n(512,2048)", "Higher\n(1024,4096)"]

    for ax, sc in zip(axes.flat, scenarios):
        sub = orc_bank_df[
            (orc_bank_df["scenario"] == sc)
            & (orc_bank_df["regime"] == "matched_neff_100")
            & (orc_bank_df["projection_seed"] == "pooled_sq_mean")
        ]
        x = np.arange(len(levels))
        width = 0.25
        for idx, (m_name, col) in enumerate([("M3_es_only", "#ff7f0e"), ("M5_es_vs", "#2ca02c"), ("M2_concat_euclidean", "#1f77b4")]):
            means, stds = [], []
            for lv in levels:
                s_lv = sub[(sub["level"] == lv) & (sub["method"] == m_name)].groupby("seed")["local_sw2"].mean()
                means.append(float(s_lv.mean()) if len(s_lv) else np.nan)
                stds.append(float(s_lv.std(ddof=1)) if len(s_lv) > 1 else 0.0)
            ax.bar(x + (idx - 1) * width, means, width, yerr=stds, capsize=3, label=METHOD_SHORT[m_name], color=col, alpha=0.88)

        # Annotate M5 - M3 % difference cleanly above error bars
        top_y = 0.0
        for li, lv in enumerate(levels):
            s_m3 = sub[(sub["level"] == lv) & (sub["method"] == "M3_es_only")].groupby("seed")["local_sw2"].mean()
            s_m5 = sub[(sub["level"] == lv) & (sub["method"] == "M5_es_vs")].groupby("seed")["local_sw2"].mean()
            s_m2 = sub[(sub["level"] == lv) & (sub["method"] == "M2_concat_euclidean")].groupby("seed")["local_sw2"].mean()
            m3, m5 = float(s_m3.mean()), float(s_m5.mean())
            if np.isfinite(m3) and np.isfinite(m5):
                rel = 100.0 * (m5 - m3) / max(abs(m3), 1e-12)
                ymax = max(
                    m3 + (float(s_m3.std(ddof=1)) if len(s_m3) > 1 else 0.0),
                    m5 + (float(s_m5.std(ddof=1)) if len(s_m5) > 1 else 0.0),
                )
                y_all = max(ymax, float(s_m2.mean()) + (float(s_m2.std(ddof=1)) if len(s_m2) > 1 else 0.0))
                top_y = max(top_y, y_all)
                ax.text(li, ymax * 1.03, f"Δ={rel:+.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        if top_y > 0:
            ax.set_ylim(0, top_y * 1.15)

        ax.set_xticks(x)
        ax.set_xticklabels(lv_labels)
        ax.set_title(SCENARIO_LABELS[sc], fontweight="bold")
        ax.set_ylabel("Local SW2 (Matched-N_eff=100, lower is better)")
        ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle("Figure 3: Local SW2 Across Oracle Precision Levels (Pooled Across 3 Projection Seeds)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, fig_dir, "fig03_oracle_precision_sw2")


def plot_fig04_projection_seed_paired_diff(fig_dir: Path, orc_bank_df: pd.DataFrame) -> None:
    """Figure 4: Paired ΔSW2 (M5 - M3) distribution across 3 independent projection seeds + pooled."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    scenarios = ["scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails"]
    pseeds = ["20261201", "20261202", "20261203", "pooled_sq_mean"]
    ps_labels = ["Seed 20261201", "Seed 20261202", "Seed 20261203", "Pooled (Sq-Mean)"]

    for ax, sc in zip(axes.flat, scenarios):
        sub = orc_bank_df[
            (orc_bank_df["scenario"] == sc)
            & (orc_bank_df["level"] == "higher")
            & (orc_bank_df["regime"] == "matched_neff_100")
        ]
        data_boxes = []
        for ps in pseeds:
            sp = sub[sub["projection_seed"].astype(str) == ps]
            m5 = sp[sp["method"] == "M5_es_vs"].groupby("seed")["local_sw2"].mean()
            m3 = sp[sp["method"] == "M3_es_only"].groupby("seed")["local_sw2"].mean()
            common = sorted(set(m5.index).intersection(m3.index))
            diffs = [float(m5.loc[s] - m3.loc[s]) for s in common]
            data_boxes.append(diffs)

        bp = ax.boxplot(data_boxes, labels=ps_labels, patch_artist=True, showmeans=True)
        for patch, col in zip(bp["boxes"], ["#aed6f1", "#a9dfbf", "#f9e79f", "#d7bde2"]):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        all_vals = [v for d in data_boxes for v in d]
        y_span = (max(all_vals) - min(all_vals)) if all_vals else 1.0
        for i, diffs in enumerate(data_boxes, 1):
            if diffs:
                ax.scatter(np.full(len(diffs), i), diffs, color="#2c3e50", s=18, alpha=0.75, zorder=4)
                wins = sum(1 for d in diffs if d < 0.0)
                ax.text(i, max(diffs) + 0.04 * y_span, f"{wins}/{len(diffs)} wins", ha="center", va="bottom", fontsize=7.5)
        if all_vals:
            ax.set_ylim(min(all_vals) - 0.08 * y_span, max(all_vals) + 0.18 * y_span)

        ax.axhline(0.0, color="#c0392b", linestyle="--", linewidth=1.2)
        ax.set_title(f"{SCENARIO_LABELS[sc]} (Higher: M=1024, L=4096)", fontweight="bold")
        ax.set_ylabel("Paired ΔSW2 = SW2(ES+VS) - SW2(ES)")
        ax.tick_params(axis="x", rotation=12)

    fig.suptitle("Figure 4: Paired Local SW2 Improvement Across Independent Projection Seeds (Matched-N_eff=100)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, fig_dir, "fig04_projection_seed_paired_diff")


def plot_fig05_natural_softmax_neff_sw2(fig_dir: Path, bank_df: pd.DataFrame) -> None:
    """Figure 5: Relationship between N_eff and Local SW2 under Natural Softmax."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    scenarios = ["scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails"]
    methods = ["M2_concat_euclidean", "M3_es_only", "M4_vs_only", "M5_es_vs", "M6_posterior_oracle", "M7_uniform"]

    for ax, sc in zip(axes.flat, scenarios):
        sub = bank_df[(bank_df["scenario"] == sc) & (bank_df["regime"].isin(["natural_softmax", "uniform_fixed"]))]
        for m in methods:
            sm = sub[sub["method"] == m].groupby("seed")[["neff_mean", "local_sw2"]].mean()
            if len(sm) == 0:
                continue
            ax.scatter(
                sm["neff_mean"], sm["local_sw2"],
                color=METHOD_COLORS[m], label=METHOD_SHORT[m], s=36, alpha=0.82, edgecolors="white", linewidth=0.5,
            )
            ax.scatter(
                [sm["neff_mean"].mean()], [sm["local_sw2"].mean()],
                color=METHOD_COLORS[m], marker="D", s=85, edgecolors="black", linewidth=1.0, zorder=5,
            )
        ax.set_title(SCENARIO_LABELS[sc], fontweight="bold")
        ax.set_xlabel("Test Effective Sample Size (N_eff, N_ref=600)")
        ax.set_ylabel("Local SW2 (lower is better)")
        ax.legend(loc="best", fontsize=7.3)

    fig.suptitle("Figure 5: Natural Softmax (Expanded Grid) — Effective Sample Size vs Local SW2", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, fig_dir, "fig05_natural_softmax_neff_sw2")


def plot_fig06_global_matched_neff_curves(fig_dir: Path, bank_df: pd.DataFrame) -> None:
    """Figure 6: Global-Matched-N_eff (r = 0.50, 0.75, 0.90) performance curves vs Natural Softmax."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    scenarios = ["scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails"]
    ratios = [0.50, 0.75, 0.90]
    regs = ["global_matched_r50", "global_matched_r75", "global_matched_r90"]

    for ax, sc in zip(axes.flat, scenarios):
        sub = bank_df[bank_df["scenario"] == sc]
        for m in ["M2_concat_euclidean", "M3_es_only", "M4_vs_only", "M5_es_vs"]:
            ys, es = [], []
            for reg in regs:
                s = sub[(sub["method"] == m) & (sub["regime"] == reg)].groupby("seed")["local_sw2"].mean()
                ys.append(float(s.mean()))
                es.append(float(s.std(ddof=1)) / np.sqrt(max(len(s), 1)))
            ax.errorbar(ratios, ys, yerr=es, marker="o", linewidth=2.0, capsize=3, color=METHOD_COLORS[m], label=METHOD_SHORT[m])

        # Reference horizontal lines: Natural Softmax for M3 & M5 + Uniform
        for m, ls in [("M3_es_only", "--"), ("M5_es_vs", "-.")]:
            v = sub[(sub["method"] == m) & (sub["regime"] == "natural_softmax")]["local_sw2"].mean()
            ax.axhline(v, color=METHOD_COLORS[m], linestyle=ls, alpha=0.55, linewidth=1.2, label=f"{METHOD_SHORT[m]} Nat")
        vu = sub[sub["method"] == "M7_uniform"]["local_sw2"].mean()
        ax.axhline(vu, color=METHOD_COLORS["M7_uniform"], linestyle=":", linewidth=1.3, label="M7 Uniform")

        ax.set_xticks(ratios)
        ax.set_xticklabels(["r=0.50\n(N=300)", "r=0.75\n(N=450)", "r=0.90\n(N=540)"])
        ax.set_title(SCENARIO_LABELS[sc], fontweight="bold")
        ax.set_xlabel("Calibration Global ESS Ratio r")
        ax.set_ylabel("Local SW2 (mean ± SE across 10 seeds)")
        ax.legend(loc="best", fontsize=6.8, ncol=2)

    fig.suptitle("Figure 6: Deployable Global-Matched-N_eff Calibration Performance Curves", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, fig_dir, "fig06_global_matched_neff_curves")


def plot_fig07_ess_floor_curves(fig_dir: Path, bank_df: pd.DataFrame) -> None:
    """Figure 7: ESS-floor-constrained Calibration performance & stability vs Natural Softmax."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    scenarios = ["scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails"]
    x_labels = ["Natural\nSoftmax", "ESS-Floor\nr=0.50", "ESS-Floor\nr=0.75", "ESS-Floor\nr=0.90"]
    regs = ["natural_softmax", "ess_floor_r50", "ess_floor_r75", "ess_floor_r90"]
    x = np.arange(len(regs))

    for ax, sc in zip(axes.flat, scenarios):
        sub = bank_df[bank_df["scenario"] == sc]
        for m in ["M2_concat_euclidean", "M3_es_only", "M4_vs_only", "M5_es_vs"]:
            ys, stds = [], []
            for reg in regs:
                s = sub[(sub["method"] == m) & (sub["regime"] == reg)].groupby("seed")["local_sw2"].mean()
                ys.append(float(s.mean()))
                stds.append(float(s.std(ddof=1)) if len(s) > 1 else 0.0)
            ax.errorbar(x, ys, yerr=stds, marker="s", linewidth=2.0, capsize=3, color=METHOD_COLORS[m], label=METHOD_SHORT[m])

        vu = sub[sub["method"] == "M7_uniform"]["local_sw2"].mean()
        ax.axhline(vu, color=METHOD_COLORS["M7_uniform"], linestyle=":", linewidth=1.3, label="M7 Uniform")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_title(SCENARIO_LABELS[sc], fontweight="bold")
        ax.set_ylabel("Local SW2 (mean ± seed SD)")
        ax.legend(loc="best", fontsize=7.2)

    fig.suptitle("Figure 7: ESS-Floor-Constrained Calibration vs Natural Softmax (Mean & Seed Stability)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, fig_dir, "fig07_ess_floor_curves")


def plot_fig08_sw2_vs_weight_concentration(fig_dir: Path, bank_df: pd.DataFrame) -> None:
    """Figure 8: Bias-Variance Trade-off — Local SW2 vs Weight Concentration in Scenario C & across scenarios."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    sc_c = bank_df[(bank_df["scenario"] == "scenario_c_correlation") & (bank_df["method"].isin(["M3_es_only", "M5_es_vs", "M4_vs_only", "M2_concat_euclidean"]))]
    agg = sc_c.groupby(["method", "regime"], as_index=False).mean(numeric_only=True)

    panels = [
        ("max_single_weight_mean", "Max Single Weight (mean)"),
        ("top10_weight_sum_mean", "Top-10 Weight Sum (mean)"),
        ("weight_entropy_mean", "Weight Shannon Entropy (mean)"),
    ]
    for ax, (col, xlabel) in zip(axes, panels):
        for m in ["M2_concat_euclidean", "M3_es_only", "M4_vs_only", "M5_es_vs"]:
            sm = agg[agg["method"] == m].sort_values(col)
            ax.plot(sm[col], sm["local_sw2"], marker="o", linewidth=1.8, color=METHOD_COLORS[m], label=METHOD_SHORT[m])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Scenario C Local SW2 (lower is better)")
        ax.legend(loc="best", fontsize=7.8)

    fig.suptitle("Figure 8: Scenario C Bias-Variance Trade-off — Local SW2 vs Weight Concentration Metrics", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_fig(fig, fig_dir, "fig08_sw2_vs_weight_concentration")


def plot_fig09_four_scenarios_comparison(fig_dir: Path, bank_df: pd.DataFrame) -> None:
    """Figure 9: ES vs VS vs ES+VS (+ baselines) across all 4 scenarios and 4 deployment modes."""
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.8))
    scenarios = ["scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails"]
    regimes = ["matched_neff_100", "natural_softmax", "global_matched_r75", "ess_floor_r75"]
    reg_labels = ["Matched\nN_eff=100\n(Diag)", "Natural\nSoftmax", "Global ESS\nr=0.75", "ESS-Floor\nr=0.75"]
    methods = ["M2_concat_euclidean", "M3_es_only", "M4_vs_only", "M5_es_vs"]

    for ax, sc in zip(axes.flat, scenarios):
        sub = bank_df[bank_df["scenario"] == sc]
        x = np.arange(len(regimes))
        w = 0.19
        for i, m in enumerate(methods):
            ys = [float(sub[(sub["method"] == m) & (sub["regime"] == r)]["local_sw2"].mean()) for r in regimes]
            ax.bar(x + (i - 1.5) * w, ys, w, color=METHOD_COLORS[m], label=METHOD_SHORT[m], alpha=0.9)
        vu = float(sub[sub["method"] == "M7_uniform"]["local_sw2"].mean())
        ax.axhline(vu, color=METHOD_COLORS["M7_uniform"], linestyle=":", linewidth=1.3, label="M7 Uniform")
        ax.set_xticks(x)
        ax.set_xticklabels(reg_labels)
        ax.set_title(SCENARIO_LABELS[sc], fontweight="bold")
        ax.set_ylabel("Local SW2 (Higher Oracle)")
        ax.legend(loc="best", fontsize=7.0, ncol=2)

    fig.suptitle("Figure 9: Four-Scenario Comparison of ES, VS, and ES+VS Across Deployment Modes", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, fig_dir, "fig09_four_scenarios_comparison")


def plot_fig10_posterior_entropy_terciles(fig_dir: Path, entropy_df: pd.DataFrame) -> None:
    """Figure 10: Performance stratified by post-hoc Posterior Entropy terciles (Low / Medium / High)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    groups = ["low", "medium", "high"]
    x = np.arange(len(groups))
    sc_c = entropy_df[entropy_df["scenario"] == "scenario_c_correlation"]

    configs = [
        ("matched_neff_100", "local_sw2", "Scenario C: Matched-N_eff=100 Local SW2"),
        ("global_matched_r75", "local_sw2", "Scenario C: Global-Matched r=0.75 Local SW2"),
        ("natural_softmax", "local_sw2", "Scenario C: Natural Softmax Local SW2"),
        ("matched_neff_100", "recall_at_30", "Scenario C: Recall@30 by Posterior Entropy"),
    ]
    for ax, (reg, met, title) in zip(axes.flat, configs):
        sub = sc_c[sc_c["regime"] == reg]
        for m in ["M2_concat_euclidean", "M3_es_only", "M4_vs_only", "M5_es_vs"]:
            ys = [float(sub[(sub["method"] == m) & (sub["entropy_group"] == g)][met].mean()) for g in groups]
            ax.plot(x, ys, marker="o", linewidth=2.0, color=METHOD_COLORS[m], label=METHOD_SHORT[m])
        ax.set_xticks(x)
        ax.set_xticklabels(["Low Entropy", "Medium Entropy", "High Entropy"])
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(met.replace("_", " ").title())
        ax.legend(loc="best", fontsize=7.5)

    fig.suptitle("Figure 10: H5 Posterior Entropy Stratification (Post-Hoc Test Grouping Only)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, fig_dir, "fig10_posterior_entropy_terciles")


def plot_fig11_checkpoint_repair(fig_dir: Path, repair_df: pd.DataFrame, curves_df: pd.DataFrame) -> None:
    """Figure 11: Checkpoint Repair before/after validation loss & Epoch 0 vs Epoch 1 trajectory."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    if len(repair_df) > 0:
        labels = [
            f"{r['scenario'].split('_')[1].upper()}-s{int(r['seed'])}-{r['method'].split('_')[0]}"
            for _, r in repair_df.iterrows()
        ]
        y = np.arange(len(labels))
        delta_orig = 1e4 * (repair_df["orig_best_val_loss"] - repair_df["init_val_loss"])
        delta_new = 1e4 * (repair_df["best_val_loss"] - repair_df["init_val_loss"])

        ax1.barh(y - 0.18, delta_orig, height=0.35, color="#e74c3c", alpha=0.85, label="MVP-1.5 Buggy (Epoch 1 > Init)")
        ax1.barh(y + 0.18, delta_new, height=0.35, color="#27ae60", alpha=0.90, label="MVP-1.5R Repaired (Epoch 0 Preserved)")
        ax1.axvline(0.0, color="black", linewidth=1.0)
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=7.8)
        ax1.set_xlabel("(Best Val Loss - Init Val Loss) × 10⁴  (<=0 Required)")
        ax1.set_title("All 13 Affected Checkpoints: Validation Loss Fix", fontweight="bold")
        ax1.legend(loc="lower right", fontsize=7.8)

    # Panel 2: Representative training validation loss curves showing immediate Epoch 1 deterioration
    if len(curves_df) > 0:
        rep_cases = [
            ("scenario_c_correlation", 2053, "M3_es_only", "#ff7f0e"),
            ("scenario_d_tails", 2047, "M5_es_vs", "#2ca02c"),
            ("scenario_d_tails", 2047, "M4_vs_only", "#9467bd"),
            ("scenario_d_tails", 2049, "M5_es_vs", "#1f77b4"),
        ]
        for sc, sd, m, col in rep_cases:
            c = curves_df[(curves_df["scenario"] == sc) & (curves_df["seed"] == sd) & (curves_df["method"] == m)].sort_values("epoch")
            if len(c) == 0:
                continue
            init_v = float(c[c["epoch"] == 0]["val_loss"].iloc[0])
            ax2.plot(
                c["epoch"], 1e3 * (c["val_loss"] - init_v),
                marker="o", markersize=3, linewidth=1.7, color=col,
                label=f"{sc.split('_')[1].upper()} s{sd} {METHOD_SHORT.get(m, m)}",
            )
        ax2.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="Epoch 0 Baseline")
        ax2.set_xlabel("Training Epoch")
        ax2.set_ylabel("(Val Loss - Init Val Loss) × 10³")
        ax2.set_title("Validation Loss Trajectory (Epoch 0 -> Early Stop)", fontweight="bold")
        ax2.legend(loc="best", fontsize=7.5)

    fig.suptitle("Figure 11: Task 1 Checkpoint Initialization Bug Repair (13 Affected Runs)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, fig_dir, "fig11_checkpoint_repair_before_after")


def plot_fig12_bootstrap_ci_comparison(fig_dir: Path, paired_df: pd.DataFrame) -> None:
    """Figure 12: Crossed-Cluster Bootstrap vs Legacy Nested Bootstrap 95% CI Comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    scenarios = ["scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails"]

    for ax, (reg, title) in zip(
        axes,
        [
            ("matched_neff_100", "Matched-N_eff=100 (M5 ES+VS vs M3 ES-only)"),
            ("global_matched_r75", "Global-Matched r=0.75 (M5 ES+VS vs M3 ES-only)"),
        ],
    ):
        sub = paired_df[
            (paired_df["regime"] == reg)
            & (paired_df["method_a"] == "M5_es_vs")
            & (paired_df["method_b"] == "M3_es_only")
            & (paired_df["metric"] == "local_sw2")
        ]
        y = np.arange(len(scenarios))
        for i, sc in enumerate(scenarios):
            row = sub[sub["scenario"] == sc]
            if len(row) == 0:
                continue
            r = row.iloc[0]
            pt = float(r["rel_diff_pct"])
            c_lo, c_hi = float(r["crossed_rel_ci95_low_pct"]), float(r["crossed_rel_ci95_high_pct"])
            l_lo, l_hi = float(r["legacy_rel_ci95_low_pct"]), float(r["legacy_rel_ci95_high_pct"])

            ax.errorbar(
                pt, i + 0.14, xerr=[[pt - c_lo], [c_hi - pt]],
                fmt="o", color="#1f77b4", ecolor="#1f77b4", elinewidth=2.4, capsize=4,
                label="Crossed-Cluster Bootstrap 95% CI" if i == 0 else "",
            )
            ax.errorbar(
                pt, i - 0.14, xerr=[[pt - l_lo], [l_hi - pt]],
                fmt="s", color="#e67e22", ecolor="#e67e22", elinewidth=1.8, capsize=4, alpha=0.85,
                label="Legacy Nested Bootstrap 95% CI" if i == 0 else "",
            )
            ax.text(max(c_hi, l_hi) + 0.12, i, f"ratio={r['ci_width_ratio_crossed_over_legacy']:.2f}x", va="center", fontsize=7.8)

        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.axvline(2.0, color="#c0392b", linestyle=":", linewidth=1.5, label="+2% Non-Inferiority Margin")
        ax.set_yticks(y)
        ax.set_yticklabels([SCENARIO_LABELS[s] for s in scenarios])
        ax.set_xlabel("Relative Local SW2 Difference: (ES+VS - ES) / ES (%)")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="center left", fontsize=7.4, framealpha=0.92)

    fig.suptitle("Figure 12: Crossed-Cluster vs Legacy Nested Bootstrap 95% Confidence Intervals", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, fig_dir, "fig12_bootstrap_ci_comparison")


def generate_all_12_figures(
    fig_dir: Path,
    verdict: Dict[str, Any],
    ss_df: pd.DataFrame,
    orc_bank_df: pd.DataFrame,
    bank_df: pd.DataFrame,
    entropy_df: pd.DataFrame,
    repair_df: pd.DataFrame,
    curves_df: pd.DataFrame,
    paired_df: pd.DataFrame,
) -> None:
    """Generate all 12 required figures in both PNG (300 DPI) and vector PDF formats."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()
    plot_fig01_research_framework(fig_dir, verdict)
    plot_fig02_oracle_convergence(fig_dir, ss_df)
    plot_fig03_oracle_precision_sw2(fig_dir, orc_bank_df)
    plot_fig04_projection_seed_paired_diff(fig_dir, orc_bank_df)
    plot_fig05_natural_softmax_neff_sw2(fig_dir, bank_df)
    plot_fig06_global_matched_neff_curves(fig_dir, bank_df)
    plot_fig07_ess_floor_curves(fig_dir, bank_df)
    plot_fig08_sw2_vs_weight_concentration(fig_dir, bank_df)
    plot_fig09_four_scenarios_comparison(fig_dir, bank_df)
    plot_fig10_posterior_entropy_terciles(fig_dir, entropy_df)
    plot_fig11_checkpoint_repair(fig_dir, repair_df, curves_df)
    plot_fig12_bootstrap_ci_comparison(fig_dir, paired_df)
