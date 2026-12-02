"""Unified publication-quality plotting utilities for DCLF-MVP-1.3 (PNG 300 DPI + PDF)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCENARIO_ORDER = [
    "scenario_a_mean",
    "scenario_b_variance",
    "scenario_c_correlation",
    "scenario_d_tails",
]
SCENARIO_LABELS = {
    "scenario_a_mean": "A: Conditional Mean",
    "scenario_b_variance": "B: Conditional Variance",
    "scenario_c_correlation": "C: Temporal Correlation",
    "scenario_d_tails": "D: Non-Gaussian Tails",
    "scenario_e_corr_tails": "E (Aux): Corr + Tails",
}
SCENARIO_SHORT = {
    "scenario_a_mean": "A (Mean)",
    "scenario_b_variance": "B (Variance)",
    "scenario_c_correlation": "C (Correlation)",
    "scenario_d_tails": "D (Tails)",
    "scenario_e_corr_tails": "E (Aux)",
}

METHOD_ORDER_8 = [
    "euclidean",
    "mse_metric",
    "es_metric",
    "vs_metric",
    "tw_metric",
    "es_vs_metric",
    "es_tw_metric",
    "fcdm",
]
METHOD_LABELS = {
    "euclidean": "M0: Euclidean",
    "mse_metric": "M1: MSE (Hist.)",
    "es_metric": "M2: ES",
    "vs_metric": "M3: VS",
    "tw_metric": "M4: TW",
    "es_vs_metric": "M5: ES+VS",
    "es_tw_metric": "M6: ES+TW",
    "fcdm": "M7: FCDM",
    "mean_only_control": "Aux: Mean-Only",
    "posterior_oracle": "Oracle*",
}
METHOD_SHORT = {
    "euclidean": "Euc",
    "mse_metric": "MSE",
    "es_metric": "ES",
    "vs_metric": "VS",
    "tw_metric": "TW",
    "es_vs_metric": "ES+VS",
    "es_tw_metric": "ES+TW",
    "fcdm": "FCDM",
    "mean_only_control": "MeanCtrl",
    "posterior_oracle": "Oracle*",
}
METHOD_COLORS = {
    "euclidean": "#8c96a0",
    "mse_metric": "#dd8452",
    "es_metric": "#4c72b0",
    "vs_metric": "#55a868",
    "tw_metric": "#8172b3",
    "es_vs_metric": "#64b5cd",
    "es_tw_metric": "#da8bc3",
    "fcdm": "#c44e52",
    "mean_only_control": "#ccb974",
    "posterior_oracle": "#222222",
}

SCORE_COLORS = {
    "es": "#4c72b0",
    "vs": "#55a868",
    "qs": "#dd8452",
    "tw": "#8172b3",
    "es_vs": "#64b5cd",
    "es_tw": "#da8bc3",
    "fcdm": "#c44e52",
}


def setup_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "figure.titlesize": 11.8,
            "figure.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_dual_figure(fig: plt.Figure, plots_dir: Path, stem: str) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plots_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(plots_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
