"""Regime-conditional analytic reference. No training module imports this code."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import stdtr
from scipy.stats import t as student_t
import torch

from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    build_projected_scenario_params, component_1d_cdf, component_1d_quantile,
)
from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import gaussian_abs_moment_order1

from ..data.mixed_regime_generator import RegimeFactory
from ..utils.reproducibility import rng_for


def direction_vectors(seed: int, projections: int, dimension: int) -> np.ndarray:
    matrix = rng_for(seed, 6010).standard_normal((projections, dimension))
    return matrix / np.linalg.norm(matrix, axis=-1, keepdims=True)


def midpoint_grid(size: int) -> np.ndarray:
    return (np.arange(size, dtype=np.float64) + 0.5) / size


def _component_cdf_table(params, states, grid_size, minimum_probability):
    low = np.min([
        component_1d_quantile(minimum_probability, params.means[k], params.scales[k], params.nus[k])
        for k in range(states)
    ], axis=0)
    high = np.max([
        component_1d_quantile(1 - minimum_probability, params.means[k], params.scales[k], params.nus[k])
        for k in range(states)
    ], axis=0)
    center = params.means.mean(axis=0)
    scale = np.median(params.scales, axis=0)
    position = np.linspace(0.0, 1.0, grid_size)
    a = np.arcsinh((low - center) / scale)
    b = np.arcsinh((high - center) / scale)
    grid = center[:, None] + scale[:, None] * np.sinh(a[:, None] + (b - a)[:, None] * position)
    cdfs = np.stack([
        component_1d_cdf(grid, params.means[k, :, None], params.scales[k, :, None], params.nus[k])
        for k in range(states)
    ])
    return cdfs, grid


def _linear_inversion(cdf, grid, probabilities):
    queries, directions, points = cdf.shape
    p = probabilities.expand(queries, directions, -1).contiguous()
    right = torch.searchsorted(cdf.contiguous(), p).clamp(1, points - 1)
    left = right - 1
    f0, f1 = cdf.gather(2, left), cdf.gather(2, right)
    x = grid[None].expand(queries, -1, -1)
    x0, x1 = x.gather(2, left), x.gather(2, right)
    return x0 + (x1 - x0) * ((p - f0) / (f1 - f0).clamp_min(1e-12)).clamp(0, 1)


def folded_student_t_mean(location, scale, degrees):
    """E|location + scale*T| for a standard Student-t T with df > 2."""
    ratio = np.abs(location) / scale
    return np.abs(location) * (2 * stdtr(degrees, ratio) - 1) + (
        2 * scale * (degrees + ratio ** 2) / (degrees - 1) * student_t.pdf(ratio, degrees)
    )


def component_variograms(generator, pairs):
    a, b = pairs.idx_a, pairs.idx_b
    mean = generator.component_means[:, a] - generator.component_means[:, b]
    cov = generator.component_covs
    variance = cov[:, a, a] + cov[:, b, b] - 2 * cov[:, a, b]
    std = np.sqrt(variance)
    return np.stack([
        gaussian_abs_moment_order1(mean[k], std[k]) if degrees is None
        else folded_student_t_mean(mean[k], std[k] * np.sqrt((degrees - 2) / degrees), degrees)
        for k, degrees in enumerate(generator.component_nus)
    ])


@dataclass
class OracleTargets:
    projected: torch.Tensor
    marginal_tails: torch.Tensor | None
    temporal_moments: torch.Tensor | None
    extended_moments: torch.Tensor | None
    cdf_residual: float


class AnalyticOracle:
    def __init__(self, data_config, eval_config, profile, seed, pairs, extended_pairs, tail_levels, device):
        self.factory = RegimeFactory.build(data_config)
        precision = eval_config["oracle"][profile]
        self.grid_size = precision["cdf_grid"]
        self.directions = direction_vectors(
            eval_config["projection_seed"] + seed, precision["projections"],
            data_config["forecast_length"] * data_config["channels"],
        )
        self.probabilities = midpoint_grid(precision["quantiles"])
        self.pairs, self.extended_pairs = pairs, extended_pairs
        self.tails = np.asarray(tail_levels)
        self.device = device
        self.tables = {}

    def _group_quantiles(self, generator, posterior, directions, probabilities, kind):
        shape = (len(posterior), len(directions), len(probabilities))
        result = torch.empty(shape, dtype=torch.float32, device=self.device)
        p = torch.as_tensor(probabilities, dtype=torch.float32, device=self.device)
        masses = torch.as_tensor(posterior, dtype=torch.float32, device=self.device)
        minimum = min(float(probabilities[0]), float(1.0 - probabilities[-1])) * 0.25
        residual = 0.0
        for start in range(0, len(directions), 16):
            section = slice(start, start + 16)
            key = (id(generator), kind, start)
            if key not in self.tables:
                params = build_projected_scenario_params(generator, directions[section])
                cdf, grid = _component_cdf_table(params, generator.n_states, self.grid_size, minimum)
                self.tables[key] = (params, cdf.astype(np.float32), grid.astype(np.float32))
            params, cdf, grid = self.tables[key]
            grid = torch.as_tensor(grid, device=self.device)
            table = torch.as_tensor(cdf.reshape(generator.n_states, -1), device=self.device)
            for q0 in range(0, len(posterior), 64):
                q = slice(q0, q0 + 64)
                probability_grid = (masses[q] @ table).reshape(-1, grid.shape[0], self.grid_size)
                result[q, section] = _linear_inversion(probability_grid, grid, p)
            example = result[: min(len(posterior), 3), section, ::max(1, len(p) // 9)].cpu().numpy()
            weights = posterior[: len(example)]
            exact = sum(
                weights[:, k, None, None] * component_1d_cdf(
                    example, params.means[k, None, :, None], params.scales[k, None, :, None], params.nus[k],
                )
                for k in range(generator.n_states)
            )
            residual = max(residual, float(np.max(np.abs(exact - probabilities[::max(1, len(p) // 9)]))))
        return result, residual

    @torch.no_grad()
    def targets(self, histories, regimes, extrapolate: bool = False, marginal: bool = True):
        shape = (len(histories), len(self.directions), len(self.probabilities))
        projected = torch.empty(shape, device=self.device, dtype=torch.float32)
        if marginal:
            dim = self.directions.shape[1]
            tails = torch.empty((len(histories), dim, len(self.tails)), device=self.device)
            moments = torch.empty((len(histories), len(self.pairs.weights)), device=self.device)
            extended = torch.empty((len(histories), len(self.extended_pairs.weights)), device=self.device)
        else:
            tails = moments = extended = None
        residual = 0.0
        for regime in sorted(set(regimes)):
            index = np.flatnonzero(regimes == regime)
            generator = self.factory.generator(regime, extrapolate)
            posterior = self.factory.history.posterior_prob(histories[index] - self.factory.history_offset(regime))
            projected[index], error = self._group_quantiles(
                generator, posterior, self.directions, self.probabilities, "sliced",
            )
            residual = max(residual, error)
            if marginal:
                tails[index], error = self._group_quantiles(
                    generator, posterior, np.eye(dim), self.tails, "marginal",
                )
                residual = max(residual, error)
                moments[index] = torch.as_tensor(
                    posterior @ component_variograms(generator, self.pairs), dtype=torch.float32, device=self.device,
                )
                extended[index] = torch.as_tensor(
                    posterior @ component_variograms(generator, self.extended_pairs), dtype=torch.float32, device=self.device,
                )
        return OracleTargets(projected, tails, moments, extended, residual)

    @staticmethod
    def geometry(query, reference):
        reference_vector = reference.flatten(1)
        scale = reference_vector.shape[1] ** -0.5
        return torch.cdist(query.flatten(1), reference_vector) * scale
