"""Cross-fitted Tail-Weighted CRPS (TWCRPS) divergence estimator (Section 6.4).

Uses composite Gauss-Legendre quadrature strictly interior to [0, 0.1], [0.1, 0.9], [0.9, 1.0]
so quadrature never crosses the discontinuities of w(tau) = 1 + kappa * 1_{tau<=0.1 or tau>=0.9}.
Primary kappa=4.0; auxiliary kappa in {1, 2, 8} obtained by exact linearity of lower/body/upper integrals.

Theoretical scope disclosure:
    Coordinate-averaged TWCRPS measures marginal distribution and marginal tail differences;
    it is NOT a measure of multivariate joint tail dependence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from experiments.mvp1_3_structure_scoring.src.scoring.tail_weighted_crps import (
    TWCRPSQuadrature,
    build_twcrps_quadrature,
)
from experiments.mvp1_4_finite_sample.src.estimators.cross_fitting import (
    cross_fitted_per_tau_divergence_batch,
)
from experiments.mvp1_4_finite_sample.src.estimators.quantile_estimator import (
    QuantileEstimatorOutput,
    estimate_qs_from_per_tau,
)


@dataclass
class TWCRPSEstimatorOutput:
    """Cross-fitted TWCRPS divergence across nested n with lower/body/upper and kappa breakdown."""

    tw_total_by_n: Dict[int, np.ndarray]                # (P,) primary kappa=4.0
    tw_lower_by_n: Dict[int, np.ndarray]                # (P,) [0, 0.1] weighted by 2*(1+kappa_primary)
    tw_body_by_n: Dict[int, np.ndarray]                 # (P,) [0.1, 0.9] weighted by 2
    tw_upper_by_n: Dict[int, np.ndarray]                # (P,) [0.9, 1.0] weighted by 2*(1+kappa_primary)
    tw_kappa_by_n: Dict[int, Dict[float, np.ndarray]]   # kappa in {1, 2, 4, 8}
    is_cross_fitted_by_n: Dict[int, bool]
    fit_size_min_by_n: Dict[int, int]
    estimator_type_by_n: Dict[int, str]


def assemble_twcrps_from_quad_div(
    quad_div_by_n: Dict[int, np.ndarray],
    quad: TWCRPSQuadrature,
    kappa_aux: Sequence[float],
    is_cf_by_n: Dict[int, bool],
    fit_size_by_n: Dict[int, int],
) -> TWCRPSEstimatorOutput:
    """Integrate per-node cross-fitted divergences into total, lower, body, upper, and kappa variants."""
    w_all = quad.int_weights
    w_lo = quad.int_weights[quad.lower_mask]
    w_bd = quad.int_weights[quad.body_mask]
    w_up = quad.int_weights[quad.upper_mask]
    k_prim = float(quad.kappa)
    all_kappas = sorted(set([k_prim] + [float(k) for k in kappa_aux]))

    tw_tot: Dict[int, np.ndarray] = {}
    tw_lo: Dict[int, np.ndarray] = {}
    tw_bd: Dict[int, np.ndarray] = {}
    tw_up: Dict[int, np.ndarray] = {}
    tw_kap: Dict[int, Dict[float, np.ndarray]] = {}
    est_type: Dict[int, str] = {}

    for n, d_pl in quad_div_by_n.items():
        lo = d_pl[:, quad.lower_mask] @ w_lo
        bd = d_pl[:, quad.body_mask] @ w_bd
        up = d_pl[:, quad.upper_mask] @ w_up
        tot = d_pl @ w_all  # identically lo + bd + up

        tw_tot[n] = tot
        tw_lo[n] = lo
        tw_bd[n] = bd
        tw_up[n] = up
        # Exact linearity in (1 + kappa): lower/upper scale as (1 + k) / (1 + k_prim)
        tw_kap[n] = {
            k: bd + ((1.0 + k) / (1.0 + k_prim)) * (lo + up)
            for k in all_kappas
        }
        est_type[n] = "kfold_cross_fitted" if is_cf_by_n[n] else "naive_plugin_n1_biased"

    return TWCRPSEstimatorOutput(
        tw_total_by_n=tw_tot,
        tw_lower_by_n=tw_lo,
        tw_body_by_n=tw_bd,
        tw_upper_by_n=tw_up,
        tw_kappa_by_n=tw_kap,
        is_cross_fitted_by_n=dict(is_cf_by_n),
        fit_size_min_by_n=dict(fit_size_by_n),
        estimator_type_by_n=est_type,
    )


def estimate_twcrps_nested_batch(
    y_p: torch.Tensor,
    y_q: torch.Tensor,
    sample_sizes: Sequence[int],
    quad: Optional[TWCRPSQuadrature] = None,
    kappa_aux: Sequence[float] = (1.0, 2.0, 8.0),
    folds_by_n: Optional[Dict[int, int]] = None,
    batch_pairs: int = 50,
) -> TWCRPSEstimatorOutput:
    """Standalone cross-fitted TWCRPS divergence estimator across nested sample sizes."""
    qr = quad if quad is not None else build_twcrps_quadrature(tail_threshold=0.10, kappa=4.0, nodes_per_interval=32)
    sizes = sorted(int(s) for s in sample_sizes)
    quad_div_by_n: Dict[int, np.ndarray] = {}
    is_cf_by_n: Dict[int, bool] = {}
    fit_size_by_n: Dict[int, int] = {}

    for n in sizes:
        div_pl, is_cf, fit_min = cross_fitted_per_tau_divergence_batch(
            y_p[:, :n, :],
            y_q[:, :n, :],
            taus=qr.taus,
            folds_by_n=folds_by_n,
            batch_pairs=batch_pairs,
        )
        quad_div_by_n[n] = div_pl
        is_cf_by_n[n] = is_cf
        fit_size_by_n[n] = fit_min

    return assemble_twcrps_from_quad_div(
        quad_div_by_n=quad_div_by_n,
        quad=qr,
        kappa_aux=kappa_aux,
        is_cf_by_n=is_cf_by_n,
        fit_size_by_n=fit_size_by_n,
    )


def estimate_qs_and_twcrps_joint_nested_batch(
    y_p: torch.Tensor,
    y_q: torch.Tensor,
    sample_sizes: Sequence[int],
    quad: TWCRPSQuadrature,
    qs_primary_levels: Sequence[float] = (0.05, 0.10, 0.50, 0.90, 0.95),
    qs_extreme_levels: Sequence[float] = (0.01, 0.99),
    extreme_min_fit_samples: int = 200,
    kappa_aux: Sequence[float] = (1.0, 2.0, 8.0),
    folds_by_n: Optional[Dict[int, int]] = None,
    batch_pairs: int = 50,
) -> Tuple[QuantileEstimatorOutput, TWCRPSEstimatorOutput]:
    """Evaluate QS and TWCRPS simultaneously in ONE sort & cross-fitting pass per n (exact identical folds)."""
    sizes = sorted(int(s) for s in sample_sizes)
    qs_taus = sorted(set([float(t) for t in qs_primary_levels] + [float(t) for t in qs_extreme_levels]))
    n_qs = len(qs_taus)
    combined_taus = np.concatenate([np.asarray(qs_taus, dtype=np.float64), quad.taus])

    qs_div_by_n: Dict[int, np.ndarray] = {}
    tw_div_by_n: Dict[int, np.ndarray] = {}
    is_cf_by_n: Dict[int, bool] = {}
    fit_size_by_n: Dict[int, int] = {}

    for n in sizes:
        div_all, is_cf, fit_min = cross_fitted_per_tau_divergence_batch(
            y_p[:, :n, :],
            y_q[:, :n, :],
            taus=combined_taus,
            folds_by_n=folds_by_n,
            batch_pairs=batch_pairs,
        )
        qs_div_by_n[n] = div_all[:, :n_qs]
        tw_div_by_n[n] = div_all[:, n_qs:]
        is_cf_by_n[n] = is_cf
        fit_size_by_n[n] = fit_min

    qs_out = estimate_qs_from_per_tau(
        per_tau_div_by_n=qs_div_by_n,
        all_taus=qs_taus,
        primary_levels=qs_primary_levels,
        extreme_levels=qs_extreme_levels,
        is_cf_by_n=is_cf_by_n,
        fit_size_by_n=fit_size_by_n,
        extreme_min_fit_samples=extreme_min_fit_samples,
    )
    tw_out = assemble_twcrps_from_quad_div(
        quad_div_by_n=tw_div_by_n,
        quad=quad,
        kappa_aux=kappa_aux,
        is_cf_by_n=is_cf_by_n,
        fit_size_by_n=fit_size_by_n,
    )
    return qs_out, tw_out
