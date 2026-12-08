"""Scientific plots with an accompanying CSV for every figure."""
import io
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.mvp1_5_single_trajectory.src.utils.reproducibility import ROOT, output_dir
from _report_data import primary

CORE = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
COLORS = dict(zip(CORE + ["M5_shuffled", "M5_global"], [
    "#788895", "#a1a9b2", "#365d97", "#b47536", "#8072ac", "#167b72", "#282e3b", "#bd6f63", "#60838a",
], strict=True))
LABELS = dict(zip(COLORS, [
    "Euclidean", "STFT", "ES", "VS", "Fixed", "Adaptive", "Oracle NN", "Shuffled", "Validation global",
], strict=True))
METRICS = {
    "local_sw2": "Local SW2", "local_variogram": "Local variogram error", "tail_error": "Tail quantile MAE",
    "predictive_es": "Predictive ES", "predictive_vs": "Predictive VS", "spearman": "Spearman",
    "kendall": "Kendall tau", "pairwise_accuracy": "Pairwise accuracy", "recall_30": "Recall@30",
}


def _error(axis, x, data, method, **kwargs):
    average = data["mean"].to_numpy()
    errors = np.maximum(0, np.stack([average - data.ci_low, data.ci_high - average]))
    axis.errorbar(x, average, yerr=errors, color=COLORS[method], capsize=3, linewidth=1.5, **kwargs)


def _points(figures, axis, metric, methods):
    for index, method in enumerate(methods):
        _error(axis, [index], figures[figures.method == method], method, fmt="o")
    axis.set_xticks(range(len(methods)), [LABELS[m] for m in methods], rotation=25, ha="right")
    axis.set_ylabel(METRICS[metric])


def _lines(figures, axis, metric, methods, col, order):
    for method in methods:
        data = figures[figures.method == method].set_index(col).loc[order]
        _error(axis, range(len(order)), data, method, label=LABELS[method], marker="o")
    axis.set_xticks(range(len(order)), order)
    axis.set_ylabel(METRICS[metric])


def make_figures(frame, summary, comparisons, config, profile):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True, "grid.alpha": 0.22,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
    })
    folder = output_dir("figures", profile)
    ess = config["primary_ess"]
    main = primary(frame, config)

    def save(name, fig, table):
        for ext in ("png", "pdf"):
            fig.savefig(folder / f"{name}.{ext}", dpi=220)
        table.to_csv(folder / f"{name}.csv", index=False)
        plt.close(fig)

    def select(metric, methods=CORE, split="mixed_test", regimes=("ALL",), targets=None, setting="primary"):
        return summary[
            (summary.metric == metric) & summary.method.isin(methods) & (summary["split"] == split)
            & summary.regime.isin(regimes) & summary.target_ess.isin(targets or [ess])
            & (summary.setting == setting)
        ]

    def point_panels(name, metrics, methods=CORE, ncols=None):
        ncols = ncols or len(metrics)
        nrows = (len(metrics) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(5.2 * ncols, 3.7 * nrows), layout="constrained")
        pieces = []
        for axis, metric in zip(axes.flat, metrics, strict=True):
            data = select(metric, methods)
            _points(data, axis, metric, methods)
            pieces.append(data)
        save(name, fig, pd.concat(pieces))

    for name, metric in (
        ("fig01_local_sw2_all_methods", "local_sw2"), ("fig02_local_variogram_all_methods", "local_variogram"),
        ("fig03_tail_error_all_methods", "tail_error"),
    ):
        point_panels(name, (metric,))
    point_panels("fig04_predictive_es_vs", ("predictive_es", "predictive_vs"))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    pieces = []
    methods = ["M2", "M3", "M4", "M5"]
    for ax, split, order in zip(axes, ("single_test", "mixed_test"), (list("ABCD"), ["ABC", "BCD", "ABCD"]), strict=True):
        data = select("local_sw2", methods, split, order)
        _lines(data, ax, "local_sw2", methods, "regime", order)
        ax.set_title("Single-factor contexts" if split == "single_test" else "Unseen mixtures")
        pieces.append(data)
    axes[-1].legend(frameon=False)
    save("fig05_es_vs_ablation", fig, pd.concat(pieces))

    weights = main[main.method == "M5"][["split", "regime", "seed", "id", "weight_es", "weight_vs"]].copy()
    weights["group"] = weights.regime + np.where(weights["split"] == "extrapolation_test", " (ext.)", "")
    order = list(dict.fromkeys(weights["group"]))
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.8), sharex=True, layout="constrained")
    for ax, col, label in zip(axes, ("weight_es", "weight_vs"), ("ES weight", "VS weight"), strict=True):
        ax.boxplot([weights.loc[weights.group == name, col] for name in order], tick_labels=order, showfliers=False)
        ax.set_ylabel(label)
        ax.axhline(0.5, color="#8a9092", linewidth=0.8)
    save("fig06_adaptive_weights_by_regime", fig, weights)

    stability = weights[weights["split"] == "mixed_test"].groupby(["seed", "regime"]).agg(
        mean_es=("weight_es", "mean"), std_es=("weight_es", "std"),
        mean_vs=("weight_vs", "mean"), std_vs=("weight_vs", "std"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(7.8, 3.9), layout="constrained")
    for regime, values in stability.groupby("regime"):
        ax.plot(values.seed, values.mean_es, marker="o", label=regime)
    ax.set_xticks(sorted(stability.seed.unique()))
    ax.tick_params(axis="x", labelrotation=30)
    ax.set_ylabel("Seed mean of ES weight")
    ax.legend(frameon=False)
    save("fig07_weight_stability", fig, stability)

    for name, column, order, kwargs, xlabel in (
        ("fig08_ess_comparison", "target_ess", config["ess"], {"targets": config["ess"]}, "Target effective sample size"),
        ("fig09_reference_pool_scaling", "reference_size",
         config["pilot_reference_sizes" if profile == "pilot" else "reference_sizes"],
         {"setting": "reference_scaling"}, "Independent reference contexts"),
    ):
        fig, ax = plt.subplots(figsize=(7.8, 3.9), layout="constrained")
        data = select("local_sw2", **kwargs)
        _lines(data, ax, "local_sw2", CORE, column, order)
        ax.set_xlabel(xlabel)
        ax.legend(frameon=False, ncols=2)
        save(name, fig, pd.concat([data, select("ess_observed", **kwargs)]))

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.9), layout="constrained")
    regimes = ["ABC", "BCD", "ABCD"]
    pieces = []
    for ax, metric in zip(axes, ("local_sw2", "local_variogram", "tail_error"), strict=True):
        data = pd.concat([select(metric, split=split, regimes=regimes) for split in ("mixed_test", "extrapolation_test")])
        data["label"] = data.regime + np.where(data["split"] == "extrapolation_test", "*", "")
        _lines(data, ax, metric, CORE, "label", regimes + [name + "*" for name in regimes])
        ax.tick_params(axis="x", labelrotation=20)
        pieces.append(data)
    axes[0].set_xlabel("* Parameter extrapolation")
    axes[-1].legend(frameon=False, ncols=2)
    save("fig10_mixed_regime_generalization", fig, pd.concat(pieces))

    point_panels("fig11_distance_oracle_correlation", ("spearman", "kendall", "pairwise_accuracy", "recall_30"), ncols=2)
    point_panels("fig12_weight_shuffle_ablation", ("local_sw2", "predictive_es", "predictive_vs"),
                 ["M5", "M5_shuffled", "M4", "M5_global"])

    historical_path = "experiments/mvp1_1/outputs/raw/per_seed_results.csv"
    historical = pd.read_csv(io.StringIO(subprocess.check_output(["git", "show", f"HEAD:{historical_path}"], cwd=ROOT, text=True)))
    historical = historical[historical.method == "es_metric"][["scenario", "seed", "posterior_sw2"]].copy()
    historical["regime"] = historical.scenario.str.split("_").str[1].str.upper()
    historical = historical.rename(columns={"posterior_sw2": "local_sw2"}).assign(protocol="MVP-1.1 MC oracle")
    current = main[(main["split"] == "single_test") & (main.method == "M2")]
    current = current.groupby(["regime", "seed"], as_index=False)["local_sw2"].mean().assign(protocol="MVP-1.5 analytic oracle")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    for ax, data, label in zip(
        axes, (current, historical), ("New single-trajectory evaluation", "Historical MC evaluation"), strict=True,
    ):
        ax.boxplot([data.loc[data.regime == name, "local_sw2"] for name in "ABCD"], tick_labels=list("ABCD"))
        ax.set_title(label)
        ax.set_ylabel("Local SW2")
    fig.supxlabel("Protocols differ in history length, reference weighting and oracle precision")
    save("fig13_single_trajectory_vs_previous_mc", fig, pd.concat([current, historical], ignore_index=True))

    data = comparisons[comparisons.family == "primary_sw2"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
    for index, values in data.iterrows():
        ax.hlines(index, values.ci_low, values.ci_high, color=COLORS[values.comparator], linewidth=2)
        ax.scatter(values.difference, index, color=COLORS[values.comparator])
    ax.axvline(0, color="#4b4c4d", linewidth=0.8)
    ax.set_yticks(range(len(data)), [f"M5 vs {method}" for method in data.comparator])
    ax.set_xlabel("Paired change in Local SW2 and 95% hierarchical CI")
    ax.invert_yaxis()
    save("fig14_error_confidence_intervals", fig, data)
