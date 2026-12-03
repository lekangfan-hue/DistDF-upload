"""Cross-fitted Quantile Score (QS) divergence estimator (Section 6.3).

Primary quantile levels: tau in {0.05, 0.10, 0.50, 0.90, 0.95}.
Auxiliary extreme levels: tau in {0.01, 0.99}, flagged reliable ONLY when fitting fold >= 200 samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from experiments.mvp1_4_finite_sample.src.estimators.cross_fitting import (
    cross_fitted_per_tau_divergence_batch,
)


@dataclass
class QuantileEstimatorOutput:
    """Cross-fitted QS divergence across nested sample sizes and per-quantile levels."""

    qs_primary_by_n: Dict[int, np.ndarray]                # (P,) average over primary 5 taus
    per_tau_by_n: Dict[int, Dict[float, np.ndarray]]      # all primary + extreme taus
    is_cross_fitted_by_n: Dict[int, bool]
    fit_size_min_by_n: Dict[int, int]
    extreme_reliable_by_n: Dict[int, bool]                # fit_size_min >= extreme_min_fit_samples
    estimator_type_by_n: Dict[int, str]


def estimate_qs_from_per_tau(
    per_tau_div_by_n: Dict[int, np.ndarray],
    all_taus: Sequence[float],
    primary_levels: Sequence[float],
    extreme_levels: Sequence[float],
    is_cf_by_n: Dict[int, bool],
    fit_size_by_n: Dict[int, int],
    extreme_min_fit_samples: int = 200,
) -> QuantileEstimatorOutput:
    """Assemble QuantileEstimatorOutput from precomputed per-tau cross-fitted divergences."""
    tau_list = [float(t) for t in all_taus]
    tau_to_idx = {round(t, 8): idx for idx, t in enumerate(tau_list)}
    prim_idx = [tau_to_idx[round(float(t), 8)] for t in primary_levels]
    keep_taus = sorted(set([float(t) for t in primary_levels] + [float(t) for t in extreme_levels]))

    qs_primary: Dict[int, np.ndarray] = {}
    per_tau_map: Dict[int, Dict[float, np.ndarray]] = {}
    ext_rel: Dict[int, bool] = {}
    est_type: Dict[int, str] = {}

    for n, div_pl in per_tau_div_by_n.items():
        qs_primary[n] = np.mean(div_pl[:, prim_idx], axis=1)
        per_tau_map[n] = {t: div_pl[:, tau_to_idx[round(t, 8)]].copy() for t in keep_taus}
        ext_rel[n] = bool(is_cf_by_n[n] and fit_size_by_n[n] >= int(extreme_min_fit_samples))
        est_type[n] = "kfold_cross_fitted" if is_cf_by_n[n] else "naive_plugin_n1_biased"

    return QuantileEstimatorOutput(
        qs_primary_by_n=qs_primary,
        per_tau_by_n=per_tau_map,
        is_cross_fitted_by_n=dict(is_cf_by_n),
        fit_size_min_by_n=dict(fit_size_by_n),
        extreme_reliable_by_n=ext_rel,
        estimator_type_by_n=est_type,
    )


def estimate_quantile_nested_batch(
    y_p: torch.Tensor,
    y_q: torch.Tensor,
    sample_sizes: Sequence[int],
    primary_levels: Sequence[float] = (0.05, 0.10, 0.50, 0.90, 0.95),
    extreme_levels: Sequence[float] = (0.01, 0.99),
    extreme_min_fit_samples: int = 200,
    folds_by_n: Optional[Dict[int, int]] = None,
    batch_pairs: int = 50,
) -> QuantileEstimatorOutput:
    """Standalone cross-fitted QS divergence estimator across nested sample sizes."""
    sizes = sorted(int(s) for s in sample_sizes)
    all_taus = sorted(set([float(t) for t in primary_levels] + [float(t) for t in extreme_levels]))
    per_tau_div_by_n: Dict[int, np.ndarray] = {}
    is_cf_by_n: Dict[int, bool] = {}
    fit_size_by_n: Dict[int, int] = {}

    for n in sizes:
        div_pl, is_cf, fit_min = cross_fitted_per_tau_divergence_batch(
            y_p[:, :n, :],
            y_q[:, :n, :],
            taus=all_taus,
            folds_by_n=folds_by_n,
            batch_pairs=batch_pairs,
        )
        per_tau_div_by_n[n] = div_pl
        is_cf_by_n[n] = is_cf
        fit_size_by_n[n] = fit_min

    return estimate_qs_from_per_tau(
        per_tau_div_by_n=per_tau_div_by_n,
        all_taus=all_taus,
        primary_levels=primary_levels,
        extreme_levels=extreme_levels,
        is_cf_by_n=is_cf_by_n,
        fit_size_by_n=fit_size_by_n,
        extreme_min_fit_samples=extreme_min_fit_samples,
    )
