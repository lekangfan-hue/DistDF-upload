"""Exact Gaussian & Student-t projected and marginal mixture CDFs (float64)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    ProjectedScenarioParams,
    build_projected_scenario_params,
    component_1d_cdf,
    component_1d_quantile,
    generate_nested_projections,
    projected_mixture_cdf,
)


@dataclass
class MarginalScenarioParams:
    """Exact 1D marginal parameters for every future coordinate d in {0..D_Y-1}."""

    means: np.ndarray            # (K, D_Y) float64
    scales: np.ndarray           # (K, D_Y) float64 (std for Gaussian; s = sqrt((nu-2)/nu)*std for Student-t)
    variances: np.ndarray        # (K, D_Y) float64 exact Var(Y_d | z=k)
    nus: List[Optional[float]]
    homogeneous_across_coords: bool  # True when all D_Y coords share identical (mean, scale, nu)

    @property
    def n_states(self) -> int:
        return int(self.means.shape[0])

    @property
    def n_coords(self) -> int:
        return int(self.means.shape[1])


def build_marginal_scenario_params(generator) -> MarginalScenarioParams:
    """Extract exact float64 marginal location, scale, variance, and df for all D_Y coordinates."""
    means = np.asarray(generator.component_means, dtype=np.float64)  # (K, D_Y)
    k_states, d_y = means.shape
    variances = np.empty((k_states, d_y), dtype=np.float64)
    scales = np.empty((k_states, d_y), dtype=np.float64)
    nus: List[Optional[float]] = [None if nu is None else float(nu) for nu in generator.component_nus]

    for k in range(k_states):
        v = np.diag(np.asarray(generator.component_covs[k], dtype=np.float64))
        if np.any(v <= 0.0):
            raise ValueError(f"Non-positive marginal variance in component {k}")
        variances[k] = v
        nu = nus[k]
        if nu is None:
            scales[k] = np.sqrt(v)
        else:
            if nu <= 2.0:
                raise ValueError(f"Student-t requires nu > 2 for finite variance, got {nu}")
            scales[k] = np.sqrt(((nu - 2.0) / nu) * v)

    homog = bool(
        np.allclose(means, means[:, :1], atol=1e-14)
        and np.allclose(scales, scales[:, :1], atol=1e-14)
    )
    return MarginalScenarioParams(
        means=means,
        scales=scales,
        variances=variances,
        nus=nus,
        homogeneous_across_coords=homog,
    )


def marginal_mixture_cdf(
    t: np.ndarray,
    posterior_weights: np.ndarray,
    marg_params: MarginalScenarioParams,
    coord_idx: Optional[int] = None,
) -> np.ndarray:
    """Evaluate exact marginal mixture CDF F_d(t | X) = sum_k q_k(X) F_{k,d}(t)."""
    q = np.asarray(posterior_weights, dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    t64 = np.asarray(t, dtype=np.float64)

    if coord_idx is not None:
        out = np.zeros_like(t64, dtype=np.float64)
        for k in range(marg_params.n_states):
            fk = component_1d_cdf(
                t64,
                float(marg_params.means[k, coord_idx]),
                float(marg_params.scales[k, coord_idx]),
                marg_params.nus[k],
            )
            out += q[:, k : k + 1] * fk
        return out

    # General (N, D_Y, L)
    out = np.zeros_like(t64, dtype=np.float64)
    for k in range(marg_params.n_states):
        fk = component_1d_cdf(
            t64,
            marg_params.means[k][None, :, None],
            marg_params.scales[k][None, :, None],
            marg_params.nus[k],
        )
        out += q[:, k : k + 1, None] * fk
    return out


__all__ = [
    "ProjectedScenarioParams",
    "MarginalScenarioParams",
    "build_projected_scenario_params",
    "build_marginal_scenario_params",
    "component_1d_cdf",
    "component_1d_quantile",
    "generate_nested_projections",
    "projected_mixture_cdf",
    "marginal_mixture_cdf",
]
