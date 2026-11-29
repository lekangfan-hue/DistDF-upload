"""Publication-quality Matplotlib figures (Figure 1 to Figure 8) saved in both PNG and PDF."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_generators import create_generator, generate_dataset_splits


METHOD_ORDER = ["euclidean", "stft", "concat_euclidean", "future_score_learned"]
METHOD_LABELS = {
    "euclidean": "Euclidean",
    "stft": "STFT",
    "concat_euclidean": "Concat-Euclidean",
    "future_score_learned": "Future-score Learned",
}
METHOD_COLORS = {
    "euclidean": "#4C78A8",
    "stft": "#F58518",
    "concat_euclidean": "#54A24B",
    "future_score_learned": "#E45756",
}
METHOD_MARKERS = {
    "euclidean": "o",
    "stft": "s",
    "concat_euclidean": "^",
    "future_score_learned": "D",
}

DATASET_ORDER = [
    "dataset_a_trend",
    "dataset_b_frequency",
    "dataset_c_heteroscedastic",
]
DATASET_TITLES = {
    "dataset_a_trend": "Dataset A: Trend-Shifting",
    "dataset_b_frequency": "Dataset B: Frequency-Shifting",
    "dataset_c_heteroscedastic": "Dataset C: Heavy-Tailed Heteroscedastic",
}


def apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300)
    fig.savefig(fig_dir / f"{stem}.pdf")
    plt.close(fig)


def plot_figure1_synthetic_examples(cfg: Dict[str, Any], fig_dir: Path) -> None:
    """Figure 1: History and future examples for all three synthetic non-stationary datasets."""
    apply_plot_style()
    fig, axes = plt.subplots(3, 2, figsize=(12, 8.5), sharex=False)
    seed = int(cfg["data"]["random_seeds"][0])
    L = int(cfg["data"]["history_length"])
    H = int(cfg["data"]["forecast_horizon"])
    t_hist = np.arange(L)
    t_fut = np.arange(L, L + H)

    for row, ds in enumerate(DATASET_ORDER):
        gen = create_generator(ds, cfg["data"])
        splits = generate_dataset_splits(
            gen,
            cfg["data"],
            seed=seed,
            sizes_override={"reference": 10, "metric_train": 2, "validation": 2, "test": 10},
        )
        # Choose two contrasting episodes by regime scalar
        scalars = np.array([gen.get_regime_scalar(c) for c in splits["test"].latent_params])
        idx_low = int(np.argmin(scalars))
        idx_high = int(np.argmax(scalars))

        for col, (ep_idx, tag) in enumerate([(idx_low, "Low-Regime Example"), (idx_high, "High-Regime Example")]):
            ax = axes[row, col]
            X = splits["test"].histories[ep_idx]
            Y = splits["test"].futures[ep_idx]
            # Plot history levels and future trajectories anchored at X[-1] for visual continuity
            for d, color, ls in [(0, "#1F77B4", "-"), (1, "#FF7F0E", "--")]:
                ax.plot(t_hist, X[:, d], color=color, linestyle=ls, linewidth=1.6, label=f"Var {d+1} History")
                fut_curve = X[-1, d] + Y[:, d]
                ax.plot(
                    np.concatenate(([L - 1], t_fut)),
                    np.concatenate(([X[-1, d]], fut_curve)),
                    color=color,
                    linestyle=ls,
                    linewidth=2.0,
                    marker="o",
                    markersize=2.8,
                    alpha=0.9,
                    label=f"Var {d+1} Future (X[-1]+Y)",
                )
            ax.axvline(L - 0.5, color="#333333", linestyle=":", linewidth=1.2)
            c = splits["test"].latent_params[ep_idx]
            if ds == "dataset_a_trend":
                info = f"slope={c['slope']:.3f}, b0={c['bias'][0]:.1f}"
            elif ds == "dataset_b_frequency":
                info = f"f_end={c['f_end']:.3f}, A={c['amplitude']:.2f}"
            else:
                info = f"sigma_start={c['sigma_start']:.2f} -> sigma_end={c['sigma_end']:.2f}"
            ax.set_title(f"{DATASET_TITLES[ds]} ({tag}: {info})", fontsize=9.5)
            ax.set_ylabel("Value")
            if row == 2:
                ax.set_xlabel("Time Step (History: 0..63 | Future: 64..75)")
            if row == 0 and col == 1:
                ax.legend(loc="upper left", frameon=True, fontsize=8, ncol=2)

    fig.suptitle("Figure 1: Synthetic Non-Stationary Time Series Examples (History and Future)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "Figure_1_synthetic_examples")


def _plot_bar_metric_comparison(
    summary_df: pd.DataFrame,
    raw_main_df: pd.DataFrame,
    metric_col: str,
    ci_low_col: str,
    ci_high_col: str,
    ylabel: str,
    title: str,
    fig_dir: Path,
    stem: str,
) -> None:
    apply_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=False)

    for ax, ds in zip(axes, DATASET_ORDER):
        sub_sum = summary_df[summary_df["dataset"] == ds].set_index("method")
        sub_raw = raw_main_df[raw_main_df["dataset"] == ds]

        x = np.arange(len(METHOD_ORDER))
        means = [sub_sum.loc[m, f"{metric_col}_mean"] for m in METHOD_ORDER]
        err_low = [sub_sum.loc[m, f"{metric_col}_mean"] - sub_sum.loc[m, ci_low_col] for m in METHOD_ORDER]
        err_high = [sub_sum.loc[m, ci_high_col] - sub_sum.loc[m, f"{metric_col}_mean"] for m in METHOD_ORDER]
        colors = [METHOD_COLORS[m] for m in METHOD_ORDER]

        bars = ax.bar(
            x,
            means,
            yerr=[err_low, err_high],
            capsize=4,
            width=0.58,
            color=colors,
            alpha=0.82,
            edgecolor="#222222",
            linewidth=0.8,
            error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
        )
        # Overlay individual seed dots for transparency (not cherry-picking best seed)
        rng_jitter = np.random.default_rng(0)
        max_points = []
        for xi, m in enumerate(METHOD_ORDER):
            vals = sub_raw[sub_raw["method"] == m][f"{metric_col}_mean"].values
            jitter = rng_jitter.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(np.full_like(vals, xi, dtype=float) + jitter, vals, color="#111111", s=14, alpha=0.55, zorder=5)
            max_points.append(max(float(np.max(vals)), means[xi] + err_high[xi]))

        y_top = max(max_points) * 1.24
        for bar, val, m_top in zip(bars, means, max_points):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                m_top + 0.025 * y_top,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER], rotation=18, ha="right")
        ax.set_title(DATASET_TITLES[ds])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, y_top)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save_fig(fig, fig_dir, stem)


def plot_figure2_oracle_sw2(summary_df: pd.DataFrame, raw_main_df: pd.DataFrame, fig_dir: Path) -> None:
    """Figure 2: Oracle SW2 comparison across 4 methods on 3 datasets (10-seed mean & 95% CI)."""
    _plot_bar_metric_comparison(
        summary_df=summary_df,
        raw_main_df=raw_main_df,
        metric_col="oracle_sw2",
        ci_low_col="oracle_sw2_ci95_low",
        ci_high_col="oracle_sw2_ci95_high",
        ylabel="Oracle Sliced Wasserstein-2 (SW2, lower is better)",
        title="Figure 2: Oracle SW2 Comparison Across Methods and Datasets (10 Seeds, Mean +/- 95% CI)",
        fig_dir=fig_dir,
        stem="Figure_2_oracle_sw2_comparison",
    )


def plot_figure3_test_energy_score(summary_df: pd.DataFrame, raw_main_df: pd.DataFrame, fig_dir: Path) -> None:
    """Figure 3: Test Energy Score comparison across 4 methods on 3 datasets."""
    _plot_bar_metric_comparison(
        summary_df=summary_df,
        raw_main_df=raw_main_df,
        metric_col="test_es",
        ci_low_col="test_es_ci95_low",
        ci_high_col="test_es_ci95_high",
        ylabel="Test Energy Score (lower is better)",
        title="Figure 3: Test Energy Score Comparison Across Methods and Datasets (10 Seeds, Mean +/- 95% CI)",
        fig_dir=fig_dir,
        stem="Figure_3_test_energy_score",
    )


def _plot_sensitivity_curve(
    df: pd.DataFrame,
    x_col: str,
    xlabel: str,
    title: str,
    fig_dir: Path,
    stem: str,
) -> None:
    apply_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), sharey=False)

    for ax, ds in zip(axes, DATASET_ORDER):
        sub = df[df["dataset"] == ds]
        xs = sorted(sub[x_col].unique())
        for m in METHOD_ORDER:
            msub = sub[sub["method"] == m]
            grouped = msub.groupby(x_col)["oracle_sw2_mean"]
            means = grouped.mean().reindex(xs).values
            stds = grouped.std(ddof=1).reindex(xs).values
            ci = 1.96 * stds / np.sqrt(max(msub["seed"].nunique(), 1))

            ax.plot(
                xs,
                means,
                label=METHOD_LABELS[m],
                color=METHOD_COLORS[m],
                marker=METHOD_MARKERS[m],
                linewidth=2.0,
                markersize=6,
            )
            ax.fill_between(xs, means - ci, means + ci, color=METHOD_COLORS[m], alpha=0.14)

        ax.set_title(DATASET_TITLES[ds])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Oracle SW2 (lower is better)")
        ax.set_xticks(xs)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.10)
    fig.tight_layout()
    _save_fig(fig, fig_dir, stem)


def plot_figure4_k_sensitivity(k_df: pd.DataFrame, fig_dir: Path) -> None:
    """Figure 4: Impact of neighborhood size K on Oracle SW2."""
    _plot_sensitivity_curve(
        df=k_df,
        x_col="K",
        xlabel="Neighborhood Size K",
        title="Figure 4: Sensitivity of Oracle SW2 to Neighborhood Size K (10 Seeds, Mean +/- 95% CI)",
        fig_dir=fig_dir,
        stem="Figure_4_k_sensitivity",
    )


def plot_figure5_tau_sensitivity(tau_df: pd.DataFrame, fig_dir: Path) -> None:
    """Figure 5: Impact of temperature tau on Oracle SW2 (fixed K=30)."""
    _plot_sensitivity_curve(
        df=tau_df,
        x_col="tau",
        xlabel="Softmax Temperature tau (K = 30)",
        title="Figure 5: Sensitivity of Oracle SW2 to Temperature tau (10 Seeds, Mean +/- 95% CI)",
        fig_dir=fig_dir,
        stem="Figure_5_tau_sensitivity",
    )


def plot_figure6_learned_weights(cfg: Dict[str, Any], ckpt_dir: Path, fig_dir: Path) -> None:
    """Figure 6: Learned group weights (lambda_t, lambda_f), temporal profile p_t, and STFT heatmap p_f."""
    apply_plot_style()
    seeds = [int(s) for s in cfg["data"]["random_seeds"]]

    fig = plt.figure(figsize=(14.0, 9.2))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.0, 1.35, 1.45], hspace=0.42, wspace=0.32)

    for row, ds in enumerate(DATASET_ORDER):
        lam_t_list, lam_f_list, pt_list, pf_list = [], [], [], []
        stft_shape = None
        hist_shape = None
        stft_freqs = None
        stft_times = None

        for s in seeds:
            p = ckpt_dir / f"{ds}_seed{s}_learned_metric.npz"
            if not p.exists():
                continue
            data = np.load(p)
            lam_t_list.append(float(data["lambda_t"]))
            lam_f_list.append(float(data["lambda_f"]))
            pt_list.append(data["p_t"])
            pf_list.append(data["p_f"])
            stft_shape = tuple(int(x) for x in data["stft_shape"])
            hist_shape = tuple(int(x) for x in data["history_shape"])
            stft_freqs = data["stft_freqs"]
            stft_times = data["stft_times"]

        lam_t_arr = np.array(lam_t_list)
        lam_f_arr = np.array(lam_f_list)
        pt_arr = np.stack(pt_list, axis=0)  # (S, L*D)
        pf_arr = np.stack(pf_list, axis=0)  # (S, D*F*T)

        # Col 0: Group weights bar (lambda_t vs lambda_f)
        ax0 = fig.add_subplot(gs[row, 0])
        means = [lam_t_arr.mean(), lam_f_arr.mean()]
        stds = [lam_t_arr.std(ddof=1), lam_f_arr.std(ddof=1)]
        bars = ax0.bar(
            ["Time (lam_t)", "STFT (lam_f)"],
            means,
            yerr=stds,
            capsize=4,
            color=["#4C78A8", "#F58518"],
            alpha=0.85,
            edgecolor="#222222",
            width=0.55,
        )
        for b, val, sd in zip(bars, means, stds):
            ax0.text(
                b.get_x() + b.get_width() / 2.0,
                val + sd + 0.03,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax0.set_ylim(0, 1.15)
        ax0.set_ylabel("Group Weight")
        ax0.set_title(f"{DATASET_TITLES[ds]}\nGroup Weights (Mean +/- SD)", fontsize=9.5)

        # Col 1: Temporal feature weight profile p_t summed across variables (shape L)
        ax1 = fig.add_subplot(gs[row, 1])
        L, D = hist_shape
        pt_reshaped = pt_arr.reshape(len(pt_list), L, D).sum(axis=2)  # (S, L)
        pt_mean = pt_reshaped.mean(axis=0)
        pt_std = pt_reshaped.std(axis=0, ddof=1)
        t_axis = np.arange(L)
        ax1.plot(t_axis, pt_mean, color="#4C78A8", linewidth=1.8, label="Learned p_t (sum over vars)")
        ax1.fill_between(t_axis, np.maximum(pt_mean - pt_std, 0.0), pt_mean + pt_std, color="#4C78A8", alpha=0.2)
        ax1.axhline(1.0 / L, color="#555555", linestyle="--", linewidth=1.1, label="Uniform (1/L)")
        ax1.set_title("Time-Domain Weight Profile p_t", fontsize=9.5)
        ax1.set_xlabel("History Time Step t (0 = oldest, 63 = most recent)")
        ax1.set_ylabel("Weight")
        if row == 0:
            ax1.legend(loc="upper left", fontsize=8)

        # Col 2: STFT time-frequency weight heatmap p_f summed across variables
        ax2 = fig.add_subplot(gs[row, 2])
        n_vars, n_freqs, n_frames = stft_shape
        pf_tf = pf_arr.reshape(len(pf_list), n_vars, n_freqs, n_frames).sum(axis=1).mean(axis=0)  # (n_freqs, n_frames)
        im = ax2.imshow(pf_tf, aspect="auto", origin="lower", cmap="YlOrRd")
        ax2.set_title("STFT Time-Frequency Weight Map p_f", fontsize=9.5)
        ax2.set_xlabel("STFT Frame Index (Time ->)")
        ax2.set_ylabel("Frequency Bin (cycles/step)")
        ax2.set_yticks(np.arange(0, n_freqs, 2))
        ax2.set_yticklabels([f"{stft_freqs[i]:.2f}" for i in range(0, n_freqs, 2)])
        ax2.set_xticks(np.arange(0, n_frames, 2))
        ax2.set_xticklabels([f"{int(stft_times[i])}" for i in range(0, n_frames, 2)])
        cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)

    fig.suptitle("Figure 6: Future-score Learned Metric Time & STFT Feature Weights (10-Seed Average)", fontsize=13, fontweight="bold", y=0.995)
    _save_fig(fig, fig_dir, "Figure_6_learned_feature_weights")


def plot_figure7_neff_vs_sw2(per_query_df: pd.DataFrame, tau_df: pd.DataFrame, fig_dir: Path) -> None:
    """Figure 7: Relationship between effective sample size n_eff and Oracle SW2."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), sharey=False)

    for ax, ds in zip(axes, DATASET_ORDER):
        # Plot per-tau trajectories (10-seed average of n_eff vs SW2) + main K=30 operating points
        sub_tau = tau_df[tau_df["dataset"] == ds]
        for m in METHOD_ORDER:
            msub = sub_tau[sub_tau["method"] == m]
            g = msub.groupby("tau")[["n_eff_mean", "oracle_sw2_mean"]].mean().sort_index()
            ax.plot(
                g["n_eff_mean"].values,
                g["oracle_sw2_mean"].values,
                color=METHOD_COLORS[m],
                marker=METHOD_MARKERS[m],
                linewidth=1.8,
                markersize=6.5,
                label=METHOD_LABELS[m],
                zorder=4,
            )
            # Annotate only the lowest-tau endpoint for the top and bottom curves cleanly
            if m in ("stft", "future_score_learned"):
                taus = g.index.values
                y_off = 5 if m == "stft" else -11
                ax.annotate(
                    f"tau={taus[0]:g}",
                    (g["n_eff_mean"].values[0], g["oracle_sw2_mean"].values[0]),
                    textcoords="offset points",
                    xytext=(-4, y_off),
                    fontsize=7.5,
                    fontweight="bold",
                    color=METHOD_COLORS[m],
                )

        # Light scatter of query-level (n_eff, sw2) for seed 2026 to illustrate spread
        sub_q = per_query_df[(per_query_df["dataset"] == ds) & (per_query_df["seed"] == per_query_df["seed"].min())]
        for m in METHOD_ORDER:
            qm = sub_q[sub_q["method"] == m]
            ax.scatter(qm["n_eff"], qm["oracle_sw2"], color=METHOD_COLORS[m], s=8, alpha=0.10, zorder=1)

        ax.set_title(DATASET_TITLES[ds])
        ax.set_xlabel("Effective Sample Size n_eff (K = 30)")
        ax.set_ylabel("Oracle SW2 (lower is better)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Figure 7: Effective Sample Size (n_eff) vs. Oracle SW2 Across Temperatures (tau = 0.1..1.0)", fontsize=12.5, fontweight="bold", y=1.10)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "Figure_7_neff_vs_sw2")


def plot_figure8_neighbor_trajectories(cfg: Dict[str, Any], ckpt_dir: Path, fig_dir: Path) -> None:
    """Figure 8: Neighbor future trajectories & weighted distributions vs Oracle and true future."""
    apply_plot_style()
    first_seed = int(cfg["data"]["random_seeds"][0])
    H = int(cfg["data"]["forecast_horizon"])
    h_axis = np.arange(1, H + 1)

    fig, axes = plt.subplots(3, 4, figsize=(15.5, 9.2), sharex=True)

    for row, ds in enumerate(DATASET_ORDER):
        case_path = ckpt_dir / f"{ds}_seed{first_seed}_case_study.npz"
        data = np.load(case_path)
        # Index 0 in saved case study is a representative query with strong gain (for Var 0)
        q_slot = 0
        true_fut = data["query_futures"][q_slot, :, 0]        # (H,)
        oracle_samp = data["oracle_samples"][q_slot, :, :, 0]  # (S, H)
        oracle_q10, oracle_med, oracle_q90 = np.quantile(oracle_samp, [0.10, 0.50, 0.90], axis=0)

        for col, m in enumerate(METHOD_ORDER):
            ax = axes[row, col]
            nb_fut = data[f"{m}_neighbor_futures"][q_slot, :, :, 0]  # (K, H)
            nb_w = data[f"{m}_neighbor_weights"][q_slot]             # (K,)
            sw2_val = float(data[f"{m}_sw2"][q_slot])

            # Draw Oracle 10-90% predictive band
            ax.fill_between(h_axis, oracle_q10, oracle_q90, color="#BBBBBB", alpha=0.40, label="Oracle 10-90% Band")
            ax.plot(h_axis, oracle_med, color="#333333", linestyle="--", linewidth=1.6, label="Oracle Median")

            # Draw top-12 highest-weight neighbor trajectories with alpha proportional to weight
            top_idx = np.argsort(nb_w)[::-1][:12]
            w_max = max(float(nb_w[top_idx[0]]), 1e-8)
            for idx in top_idx:
                alpha = 0.15 + 0.55 * (float(nb_w[idx]) / w_max)
                ax.plot(h_axis, nb_fut[idx], color=METHOD_COLORS[m], alpha=alpha, linewidth=1.0)

            # Weighted local mean
            w_mean = np.sum(nb_w[:, None] * nb_fut, axis=0)
            ax.plot(h_axis, w_mean, color=METHOD_COLORS[m], linewidth=2.2, label="Local Weighted Mean")
            ax.plot(h_axis, true_fut, color="#000000", linewidth=1.8, marker="o", markersize=2.6, label="True Future Y")

            ax.set_title(f"{METHOD_LABELS[m]} (SW2={sw2_val:.3f})", fontsize=9.5)
            if col == 0:
                ax.set_ylabel(f"{DATASET_TITLES[ds].split(':')[0]}\nFuture Increment Y (Var 1)")
            if row == 2:
                ax.set_xlabel("Forecast Horizon h")
            if row == 0 and col == 0:
                ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    fig.suptitle("Figure 8: Selected Neighbor Future Trajectories vs. Oracle Distribution (Var 1, Seed 2026)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "Figure_8_neighbor_trajectories")


def generate_all_figures(
    cfg: Dict[str, Any],
    project_root: Path,
    summary_df: pd.DataFrame,
    raw_main_df: pd.DataFrame,
    per_query_df: pd.DataFrame,
    k_df: pd.DataFrame,
    tau_df: pd.DataFrame,
) -> List[Path]:
    """Generate Figures 1 through 8 in both PNG and PDF."""
    out_dir = project_root / cfg["project"]["output_dir"]
    fig_dir = out_dir / "figures"
    ckpt_dir = out_dir / "checkpoints"

    plot_figure1_synthetic_examples(cfg, fig_dir)
    plot_figure2_oracle_sw2(summary_df, raw_main_df, fig_dir)
    plot_figure3_test_energy_score(summary_df, raw_main_df, fig_dir)
    plot_figure4_k_sensitivity(k_df, fig_dir)
    plot_figure5_tau_sensitivity(tau_df, fig_dir)
    plot_figure6_learned_weights(cfg, ckpt_dir, fig_dir)
    plot_figure7_neff_vs_sw2(per_query_df, tau_df, fig_dir)
    plot_figure8_neighbor_trajectories(cfg, ckpt_dir, fig_dir)

    return sorted(fig_dir.glob("Figure_*"))
