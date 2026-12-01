"""Analytic float64 Posterior Probabilities (Cholesky + log-sum-exp) and Projected Mixture CDF.

Key mathematical details:
    1. History posterior P(z=k | X) uses Cholesky decomposition of Sigma_X and log-sum-exp
       in float64 without directly inverting the high-dimensional covariance matrix.
    2. Gaussian projection:
           v^T Y | z=k ~ N(v^T mu_k, v^T Sigma_k v)
           F_{k,v}(t) = ndtr((t - a_{k,v}) / s_{k,v})
    3. Covariance-standardized Student-t projection (Dataset D):
           Y = sqrt((nu - 2) / chi2_nu) * L Z,  L L^T = Sigma_0  =>  Cov(Y) = Sigma_0
           v^T Y | z=k ~ t_nu(0, scale = s_{k,v})
           where s_{k,v} = sqrt(((nu - 2) / nu) * (v^T Sigma_0 v))  !=  sqrt(v^T Sigma_0 v)!
           F_{k,v}(t) = stdtr(nu, (t - a_{k,v}) / s_{k,v})
       When nu = inf (None), reduces exactly to the Gaussian limit ndtr.
    4. Exact projected mixture CDF:
           F_v(t | X) = sum_{k=1}^K q_k(X) * F_{k,v}(t)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp, ndtr, ndtri, stdtr, stdtrit

from experiments.mvp1_1.src.data_generators import (
    BaseScenarioGenerator,
    SharedHistoryModel,
)


def generate_nested_projections(
    max_projections: int = 256,
    dim: int = 128,
    seed: int = 20261201,
) -> np.ndarray:
    """Generate nested isotropic unit vectors on S^{dim-1} in float64.

    Any smaller projection count M <= max_projections uses the exact prefix `V[:M]`.
    """
    rng = np.random.default_rng(int(seed))
    vecs = rng.standard_normal((int(max_projections), int(dim))).astype(np.float64)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-15)
    return vecs / norms


class AnalyticPosteriorModel:
    """Exact float64 Bayesian posterior P(z=k | X) via Cholesky + log-sum-exp."""

    def __init__(self, history_model: SharedHistoryModel):
        self.history_model = history_model
        self.n_states = int(history_model.n_states)
        self.L = int(history_model.history_length)
        self.C_X = int(history_model.history_channels)
        self.D_X = self.L * self.C_X

        self.templates_flat = np.asarray(history_model.templates, dtype=np.float64).reshape(
            self.n_states, self.D_X
        )
        self.prior = np.asarray(history_model.prior, dtype=np.float64)
        self.prior = self.prior / np.sum(self.prior)
        self.log_prior = np.log(np.maximum(self.prior, 1e-300))

        # Build full Sigma_X in float64 and factorize via Cholesky (never invert Sigma_X directly)
        self.sigma_x = np.diag(np.asarray(history_model.noise_var_flat, dtype=np.float64))
        self.chol_x = cholesky(self.sigma_x, lower=True, check_finite=True)
        self.log_det_sigma_x = 2.0 * float(np.sum(np.log(np.diag(self.chol_x))))
        self.const_term = -0.5 * (self.D_X * np.log(2.0 * np.pi) + self.log_det_sigma_x)

    def log_likelihood(self, X: np.ndarray) -> np.ndarray:
        """Exact Gaussian log P(X | z=k) via Cholesky triangular solve, shape (N, K) float64."""
        x64 = np.asarray(X, dtype=np.float64)
        if x64.ndim == 2:
            x64 = x64[None, :, :]
        n = x64.shape[0]
        x_flat = x64.reshape(n, self.D_X)  # (N, D_X)

        log_lik = np.empty((n, self.n_states), dtype=np.float64)
        for k in range(self.n_states):
            diff_t = (x_flat - self.templates_flat[k][None, :]).T  # (D_X, N)
            whitened = solve_triangular(self.chol_x, diff_t, lower=True, check_finite=False)
            quad = np.sum(whitened ** 2, axis=0)  # (N,)
            log_lik[:, k] = self.const_term - 0.5 * quad
        return log_lik

    def posterior_prob(self, X: np.ndarray) -> np.ndarray:
        """Exact posterior probability matrix q_k(X) = P(z=k | X), shape (N, K) float64."""
        log_joint = self.log_likelihood(X) + self.log_prior[None, :]
        log_norm = logsumexp(log_joint, axis=1, keepdims=True)
        log_q = log_joint - log_norm
        # Guard against underflow while preserving strict normalization
        q = np.exp(np.maximum(log_q, -745.0))
        q = q / np.sum(q, axis=1, keepdims=True)
        return q


@dataclass
class ProjectedScenarioParams:
    """Exact 1D projected parameters for all K components and M projection directions."""

    scenario_name: str
    means: np.ndarray          # a_{k,m} = v_m^T mu_k, shape (K, M), float64
    cov_stds: np.ndarray       # sqrt(v_m^T Sigma_k v_m), shape (K, M), float64
    scales: np.ndarray         # s_{k,m}: Gaussian std or Student-t scale sqrt((nu-2)/nu * v^T Sigma v), shape (K, M)
    nus: List[Optional[float]] # length K; None denotes Gaussian limit (nu = inf)
    base_proj_stds: np.ndarray # sqrt(v_m^T Sigma_0 v_m), shape (M,), float64
    is_scale_factorable: bool  # True iff means==0 and scales[k,m] / base_proj_stds[m] is independent of m
    unit_scales: Optional[np.ndarray]  # shape (K,) if is_scale_factorable else None

    @property
    def n_states(self) -> int:
        return int(self.means.shape[0])

    @property
    def n_projections(self) -> int:
        return int(self.means.shape[1])


def build_projected_scenario_params(
    generator: BaseScenarioGenerator,
    projections: np.ndarray,
) -> ProjectedScenarioParams:
    """Project all K component distributions P(Y | z=k) onto M unit directions in float64."""
    v = np.asarray(projections, dtype=np.float64)
    if v.ndim == 1:
        v = v[None, :]
    m_proj = v.shape[0]
    k_states = generator.n_states

    means = np.empty((k_states, m_proj), dtype=np.float64)
    cov_stds = np.empty((k_states, m_proj), dtype=np.float64)
    scales = np.empty((k_states, m_proj), dtype=np.float64)

    for k in range(k_states):
        mu_k = np.asarray(generator.component_means[k], dtype=np.float64)
        cov_k = np.asarray(generator.component_covs[k], dtype=np.float64)
        means[k] = v @ mu_k
        # Quadratic form v_m^T Sigma_k v_m for all m simultaneously
        proj_var = np.einsum("mi,ij,mj->m", v, cov_k, v)
        if np.any(proj_var <= 0.0):
            raise ValueError(f"Non-positive projected variance for state {k}: min={proj_var.min()}")
        std_k = np.sqrt(proj_var)
        cov_stds[k] = std_k
        nu = generator.component_nus[k]
        if nu is None:
            scales[k] = std_k
        else:
            # CRITICAL: Student-t scale = sqrt((nu - 2) / nu) * sqrt(v^T Sigma_0 v)
            scales[k] = np.sqrt((float(nu) - 2.0) / float(nu)) * std_k

    base_cov = np.asarray(generator.base_cov, dtype=np.float64)
    base_proj_stds = np.sqrt(np.maximum(np.einsum("mi,ij,mj->m", v, base_cov, v), 1e-15))

    # Check exact scale factorization: means == 0 and scales[k, m] == unit_scale[k] * base_proj_stds[m]
    is_zero_mean = bool(np.allclose(means, 0.0, atol=1e-14))
    unit_scales = None
    is_factorable = False
    if is_zero_mean:
        ratios = scales / base_proj_stds[None, :]  # (K, M)
        if np.allclose(ratios, ratios[:, :1], rtol=1e-12, atol=1e-12):
            is_factorable = True
            unit_scales = ratios[:, 0].copy()

    return ProjectedScenarioParams(
        scenario_name=generator.scenario_name,
        means=means,
        cov_stds=cov_stds,
        scales=scales,
        nus=list(generator.component_nus),
        base_proj_stds=base_proj_stds,
        is_scale_factorable=is_factorable,
        unit_scales=unit_scales,
    )


def component_1d_cdf(x: np.ndarray, mean: np.ndarray | float, scale: np.ndarray | float, nu: Optional[float]) -> np.ndarray:
    """Evaluate exact 1D component CDF F_k(x) in float64 using ndtr / stdtr."""
    z = (np.asarray(x, dtype=np.float64) - mean) / scale
    if nu is None:
        return ndtr(z)
    return stdtr(float(nu), z)


def component_1d_quantile(u: np.ndarray, mean: np.ndarray | float, scale: np.ndarray | float, nu: Optional[float]) -> np.ndarray:
    """Evaluate exact 1D component quantile Q_k(u) in float64 using ndtri / stdtrit."""
    u64 = np.asarray(u, dtype=np.float64)
    if nu is None:
        return mean + scale * ndtri(u64)
    return mean + scale * stdtrit(float(nu), u64)


def projected_mixture_cdf(
    x: np.ndarray,
    posterior_weights: np.ndarray,
    projection: np.ndarray,
    scenario_parameters: BaseScenarioGenerator | ProjectedScenarioParams,
) -> np.ndarray:
    """Evaluate exact projected mixture CDF F_v(x | X) = sum_k q_k(X) F_{k,v}(x) in float64.

    Supports:
        - x: scalar, 1D array (T,), or array broadcastable with (N, M, ...)
        - posterior_weights: shape (K,) or (N, K)
        - projection: single direction (D,) or batch (M, D) (ignored if scenario_parameters is already ProjectedScenarioParams)
        - scenario_parameters: BaseScenarioGenerator or precomputed ProjectedScenarioParams
    """
    if isinstance(scenario_parameters, ProjectedScenarioParams):
        pp = scenario_parameters
    else:
        pp = build_projected_scenario_params(scenario_parameters, projection)

    q = np.asarray(posterior_weights, dtype=np.float64)
    squeeze_n = False
    if q.ndim == 1:
        q = q[None, :]
        squeeze_n = True

    x64 = np.asarray(x, dtype=np.float64)
    # Broadcast x64 cleanly against (N, M, ...)
    if pp.n_projections == 1:
        # Shape (N, ...)
        if x64.ndim == 0:
            x_exp = np.broadcast_to(x64, (q.shape[0], 1))
        elif x64.ndim == 1:
            x_exp = np.broadcast_to(x64[None, :], (q.shape[0], x64.shape[0]))
        else:
            x_exp = x64
        cdf = np.zeros_like(x_exp, dtype=np.float64)
        for k in range(pp.n_states):
            fk = component_1d_cdf(x_exp, pp.means[k, 0], pp.scales[k, 0], pp.nus[k])
            cdf += q[:, k : k + 1] * fk
        return cdf[0] if squeeze_n else cdf

    # Multi-projection case: expect x64 shape (N, M, L) or (M, L)
    if x64.ndim == 2:
        x_exp = np.broadcast_to(x64[None, :, :], (q.shape[0], x64.shape[0], x64.shape[1]))
    else:
        x_exp = x64
    cdf = np.zeros_like(x_exp, dtype=np.float64)
    for k in range(pp.n_states):
        fk = component_1d_cdf(
            x_exp,
            pp.means[k][None, :, None],
            pp.scales[k][None, :, None],
            pp.nus[k],
        )
        cdf += q[:, k : k + 1, None] * fk
    return cdf[0] if squeeze_n else cdf
