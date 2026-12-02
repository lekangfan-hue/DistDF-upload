"""Exact float64 quantile inversion for projected and marginal posterior mixtures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from experiments.mvp1_2_oracle_validation.src.posterior_quantile import (
    QuantileInversionResult,
    invert_projected_mixture_quantiles,
)
from experiments.mvp1_3_structure_scoring.src.oracle.posterior_cdf import (
    MarginalScenarioParams,
    ProjectedScenarioParams,
    component_1d_cdf,
    component_1d_quantile,
)


@dataclass
class MarginalQuantileResult:
    """Inverted marginal quantiles for a batch of posteriors.

    When homogeneous_across_coords=True (Scenarios B, C, D, E), quantiles has
    compact shape (N, 1, L) because all D_Y coordinates are identically distributed.
    Otherwise (Scenario A), quantiles has shape (N, D_Y, L).
    """

    quantiles: np.ndarray     # (N, 1, L) or (N, D_Y, L), float64
    max_cdf_error: float
    mean_cdf_error: float
    homogeneous: bool


def invert_marginal_mixture_quantiles(
    posterior_weights: np.ndarray,
    marg_params: MarginalScenarioParams,
    u_grid: np.ndarray,
    n_iterations: int = 44,
    cdf_tolerance: float = 1e-8,
    chunk_size: int = 128,
) -> MarginalQuantileResult:
    """Invert marginal mixture CDF F_d(q | X) = u for all (N, D_Y, L) in float64."""
    q = np.asarray(posterior_weights, dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    u64 = np.asarray(u_grid, dtype=np.float64)
    if np.any((u64 <= 0.0) | (u64 >= 1.0)):
        raise ValueError("All quantile levels u must lie strictly in (0, 1).")

    if marg_params.homogeneous_across_coords:
        # All D_Y coordinates have identical (mean, scale, nu): solve once for (N, 1, L)!
        pp_1d = ProjectedScenarioParams(
            scenario_name="marginal_1d",
            means=marg_params.means[:, :1],
            scales=marg_params.scales[:, :1],
            cov_stds=np.sqrt(marg_params.variances[:, :1]),
            nus=marg_params.nus,
            is_scale_factorable=False,
            base_proj_stds=None,
            unit_scales=None,
        )
        res = invert_projected_mixture_quantiles(
            posterior_weights=q,
            proj_params=pp_1d,
            u_grid=u64,
            n_iterations=n_iterations,
            cdf_tolerance=cdf_tolerance,
            use_scale_factorization=False,
            chunk_size=chunk_size,
        )
        return MarginalQuantileResult(
            quantiles=res.quantiles,
            max_cdf_error=res.max_cdf_error,
            mean_cdf_error=res.mean_cdf_error,
            homogeneous=True,
        )

    # Heterogeneous marginals (e.g., Scenario A where mu_{k,d} varies across d)
    pp_all = ProjectedScenarioParams(
        scenario_name="marginal_all",
        means=marg_params.means,
        scales=marg_params.scales,
        cov_stds=np.sqrt(marg_params.variances),
        nus=marg_params.nus,
        is_scale_factorable=False,
        base_proj_stds=None,
        unit_scales=None,
    )
    res = invert_projected_mixture_quantiles(
        posterior_weights=q,
        proj_params=pp_all,
        u_grid=u64,
        n_iterations=n_iterations,
        cdf_tolerance=cdf_tolerance,
        use_scale_factorization=False,
        chunk_size=chunk_size,
    )
    return MarginalQuantileResult(
        quantiles=res.quantiles,
        max_cdf_error=res.max_cdf_error,
        mean_cdf_error=res.mean_cdf_error,
        homogeneous=False,
    )


__all__ = [
    "QuantileInversionResult",
    "MarginalQuantileResult",
    "invert_projected_mixture_quantiles",
    "invert_marginal_mixture_quantiles",
]
