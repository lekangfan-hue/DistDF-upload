"""Vectorized float64 quantile inversion Q_v(u | X) = F_v^{-1}(u | X) via exact component brackets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.special import ndtr, stdtr

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    ProjectedScenarioParams,
    component_1d_cdf,
    component_1d_quantile,
)


@dataclass
class QuantileInversionResult:
    """Inverted projected quantiles and exact CDF residual diagnostics."""

    quantiles: np.ndarray     # shape (N, M, L), float64
    max_cdf_error: float      # max |F_v(Q_v(u | X) | X) - u| across all (N, M, L)
    mean_cdf_error: float     # mean |F_v(Q_v(u | X) | X) - u|
    iterations_used: int
    used_scale_factorization: bool


def _bisect_unit_scale_mixture(
    q_weights: np.ndarray,
    unit_scales: np.ndarray,
    nus: list,
    u_grid: np.ndarray,
    n_iterations: int,
    cdf_tolerance: float,
    max_extra_iterations: int = 20,
) -> Tuple[np.ndarray, float, float, int]:
    """Exact float64 bisection for zero-mean scale-factored mixtures (Scenarios B & D).

    Solves sum_k q_k F_k(z / unit_scale_k) = u for shape (N, L), then scales cleanly
    by base_proj_stds[m] with zero loss of precision (exact to 1e-16).
    """
    n_samples, k_states = q_weights.shape
    l_pts = len(u_grid)

    # Exact component quantiles Q_k(u) of shape (K, L)
    comp_q = np.stack(
        [component_1d_quantile(u_grid, 0.0, float(unit_scales[k]), nus[k]) for k in range(k_states)],
        axis=0,
    )
    lo = np.broadcast_to(np.min(comp_q, axis=0)[None, :], (n_samples, l_pts)).copy()
    hi = np.broadcast_to(np.max(comp_q, axis=0)[None, :], (n_samples, l_pts)).copy()
    u_target = u_grid[None, :]  # (1, L)

    def eval_cdf(z_mat: np.ndarray) -> np.ndarray:
        out = np.zeros_like(z_mat, dtype=np.float64)
        for k in range(k_states):
            out += q_weights[:, k : k + 1] * component_1d_cdf(z_mat, 0.0, float(unit_scales[k]), nus[k])
        return out

    # Handle degenerate intervals automatically (lo == hi -> mid == lo == hi)
    iters = int(n_iterations)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f_mid = eval_cdf(mid)
        too_low = f_mid < u_target
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)

    z_sol = 0.5 * (lo + hi)
    resid = np.abs(eval_cdf(z_sol) - u_target)
    max_err = float(np.max(resid))

    # Adaptive refinement only if any extreme tail point exceeds cdf_tolerance
    extra = 0
    while max_err > cdf_tolerance and extra < max_extra_iterations:
        mid = 0.5 * (lo + hi)
        f_mid = eval_cdf(mid)
        too_low = f_mid < u_target
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
        z_sol = 0.5 * (lo + hi)
        resid = np.abs(eval_cdf(z_sol) - u_target)
        max_err = float(np.max(resid))
        extra += 1

    return z_sol, max_err, float(np.mean(resid)), iters + extra


def _bisect_general_3d_chunk_gpu_gaussian(
    q_chunk: np.ndarray,
    proj_params: ProjectedScenarioParams,
    u_grid: np.ndarray,
    comp_lo: np.ndarray,
    comp_hi: np.ndarray,
    n_iterations: int,
    cdf_tolerance: float,
    max_extra_iterations: int = 20,
) -> Tuple[np.ndarray, float, float, int]:
    """Exact float64 GPU-accelerated vectorized bisection for all-Gaussian mixtures.

    Uses torch.special.ndtr in strict torch.float64, matching SciPy CPU ndtr to ~2e-16.
    """
    dev = torch.device("cuda")
    bsz, k_states = q_chunk.shape
    m_proj = proj_params.n_projections
    l_pts = len(u_grid)

    q_t = torch.as_tensor(q_chunk, dtype=torch.float64, device=dev)  # (B, K)
    means_t = torch.as_tensor(proj_params.means, dtype=torch.float64, device=dev)  # (K, M)
    inv_scales_t = torch.as_tensor(1.0 / proj_params.scales, dtype=torch.float64, device=dev)  # (K, M)
    u_target = torch.as_tensor(u_grid, dtype=torch.float64, device=dev).view(1, 1, l_pts)

    lo = torch.as_tensor(comp_lo, dtype=torch.float64, device=dev).unsqueeze(0).expand(bsz, m_proj, l_pts).clone()
    hi = torch.as_tensor(comp_hi, dtype=torch.float64, device=dev).unsqueeze(0).expand(bsz, m_proj, l_pts).clone()

    def eval_cdf(t_arr: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(t_arr, dtype=torch.float64)
        for k in range(k_states):
            z = (t_arr - means_t[k].view(1, m_proj, 1)) * inv_scales_t[k].view(1, m_proj, 1)
            out.addcmul_(q_t[:, k].view(bsz, 1, 1), torch.special.ndtr(z))
        return out

    iters = int(n_iterations)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        too_low = eval_cdf(mid) < u_target
        lo = torch.where(too_low, mid, lo)
        hi = torch.where(too_low, hi, mid)

    q_sol = 0.5 * (lo + hi)
    resid = torch.abs(eval_cdf(q_sol) - u_target)
    max_err = float(resid.max().item())

    extra = 0
    while max_err > cdf_tolerance and extra < max_extra_iterations:
        mid = 0.5 * (lo + hi)
        too_low = eval_cdf(mid) < u_target
        lo = torch.where(too_low, mid, lo)
        hi = torch.where(too_low, hi, mid)
        q_sol = 0.5 * (lo + hi)
        resid = torch.abs(eval_cdf(q_sol) - u_target)
        max_err = float(resid.max().item())
        extra += 1

    mean_err = float(resid.mean().item())
    return q_sol.cpu().numpy(), max_err, mean_err, iters + extra


def _bisect_general_3d_chunk(
    q_chunk: np.ndarray,
    proj_params: ProjectedScenarioParams,
    u_grid: np.ndarray,
    comp_lo: np.ndarray,
    comp_hi: np.ndarray,
    n_iterations: int,
    cdf_tolerance: float,
    max_extra_iterations: int = 20,
    allow_gpu: bool = True,
) -> Tuple[np.ndarray, float, float, int]:
    """General vectorized float64 bisection on chunk of shape (B, M, L)."""
    all_gaussian = all(nu is None for nu in proj_params.nus)
    if (
        allow_gpu
        and all_gaussian
        and torch is not None
        and torch.cuda.is_available()
        and (q_chunk.shape[0] * proj_params.n_projections * len(u_grid) >= 262144)
    ):
        return _bisect_general_3d_chunk_gpu_gaussian(
            q_chunk=q_chunk,
            proj_params=proj_params,
            u_grid=u_grid,
            comp_lo=comp_lo,
            comp_hi=comp_hi,
            n_iterations=n_iterations,
            cdf_tolerance=cdf_tolerance,
            max_extra_iterations=max_extra_iterations,
        )

    bsz, k_states = q_chunk.shape
    m_proj = proj_params.n_projections
    l_pts = len(u_grid)

    lo = np.broadcast_to(comp_lo[None, :, :], (bsz, m_proj, l_pts)).copy()
    hi = np.broadcast_to(comp_hi[None, :, :], (bsz, m_proj, l_pts)).copy()
    u_target = u_grid[None, None, :]  # (1, 1, L)

    inv_scales = 1.0 / proj_params.scales  # (K, M)

    def eval_cdf(t_arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(t_arr, dtype=np.float64)
        if all_gaussian:
            for k in range(k_states):
                z = (t_arr - proj_params.means[k][None, :, None]) * inv_scales[k][None, :, None]
                out += q_chunk[:, k : k + 1, None] * ndtr(z)
        else:
            for k in range(k_states):
                z = (t_arr - proj_params.means[k][None, :, None]) * inv_scales[k][None, :, None]
                nu = proj_params.nus[k]
                fk = ndtr(z) if nu is None else stdtr(float(nu), z)
                out += q_chunk[:, k : k + 1, None] * fk
        return out

    iters = int(n_iterations)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f_mid = eval_cdf(mid)
        too_low = f_mid < u_target
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)

    q_sol = 0.5 * (lo + hi)
    resid = np.abs(eval_cdf(q_sol) - u_target)
    max_err = float(np.max(resid))

    extra = 0
    while max_err > cdf_tolerance and extra < max_extra_iterations:
        mid = 0.5 * (lo + hi)
        f_mid = eval_cdf(mid)
        too_low = f_mid < u_target
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
        q_sol = 0.5 * (lo + hi)
        resid = np.abs(eval_cdf(q_sol) - u_target)
        max_err = float(np.max(resid))
        extra += 1

    return q_sol, max_err, float(np.mean(resid)), iters + extra


def invert_projected_mixture_quantiles(
    posterior_weights: np.ndarray,
    proj_params: ProjectedScenarioParams,
    u_grid: np.ndarray,
    n_iterations: int = 40,
    cdf_tolerance: float = 1e-7,
    use_scale_factorization: bool = True,
    chunk_size: int = 64,
) -> QuantileInversionResult:
    """Invert exact projected mixture CDF F_v(t | X) = u for all (N, M, L) in float64.

    Initial brackets are set to the exact analytical extrema across mixture components:
        L_m(u) = min_k Q_{k, v_m}(u),   U_m(u) = max_k Q_{k, v_m}(u)
    which mathematically guarantees Q_{v_m}(u | X) in [L_m(u), U_m(u)].
    """
    q = np.asarray(posterior_weights, dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    u64 = np.asarray(u_grid, dtype=np.float64)
    if np.any((u64 <= 0.0) | (u64 >= 1.0)):
        raise ValueError("All quantile levels u must lie strictly in (0, 1).")

    n_samples = q.shape[0]
    m_proj = proj_params.n_projections
    l_pts = len(u64)

    # Exact scale-factored path for zero-mean homogeneous-covariance-direction scenarios (B & D)
    if use_scale_factorization and proj_params.is_scale_factorable and proj_params.unit_scales is not None:
        z_sol, max_err, mean_err, iters = _bisect_unit_scale_mixture(
            q_weights=q,
            unit_scales=proj_params.unit_scales,
            nus=proj_params.nus,
            u_grid=u64,
            n_iterations=n_iterations,
            cdf_tolerance=cdf_tolerance,
        )
        # Q_{v_m}(u | X) = base_proj_stds[m] * z_sol(u | X) — exact to machine precision
        quantiles = z_sol[:, None, :] * proj_params.base_proj_stds[None, :, None]
        if not np.all(np.isfinite(quantiles)):
            raise RuntimeError("Non-finite quantiles encountered in scale-factored inversion.")
        return QuantileInversionResult(
            quantiles=quantiles,
            max_cdf_error=max_err,
            mean_cdf_error=mean_err,
            iterations_used=iters,
            used_scale_factorization=True,
        )

    # General 3D chunked path for Scenarios A, C, or explicit non-factored verification
    comp_q = np.empty((proj_params.n_states, m_proj, l_pts), dtype=np.float64)
    for k in range(proj_params.n_states):
        comp_q[k] = component_1d_quantile(
            u64[None, :],
            proj_params.means[k][:, None],
            proj_params.scales[k][:, None],
            proj_params.nus[k],
        )
    comp_lo = np.min(comp_q, axis=0)  # (M, L)
    comp_hi = np.max(comp_q, axis=0)  # (M, L)

    quantiles = np.empty((n_samples, m_proj, l_pts), dtype=np.float64)
    max_err_all = 0.0
    sum_mean_err = 0.0
    max_iters = int(n_iterations)

    for start in range(0, n_samples, int(chunk_size)):
        end = min(start + int(chunk_size), n_samples)
        q_sol, m_err, avg_err, iters = _bisect_general_3d_chunk(
            q_chunk=q[start:end],
            proj_params=proj_params,
            u_grid=u64,
            comp_lo=comp_lo,
            comp_hi=comp_hi,
            n_iterations=n_iterations,
            cdf_tolerance=cdf_tolerance,
        )
        quantiles[start:end] = q_sol
        max_err_all = max(max_err_all, m_err)
        sum_mean_err += avg_err * (end - start)
        max_iters = max(max_iters, iters)

    if not np.all(np.isfinite(quantiles)):
        raise RuntimeError("Non-finite quantiles encountered in general 3D inversion.")

    return QuantileInversionResult(
        quantiles=quantiles,
        max_cdf_error=max_err_all,
        mean_cdf_error=sum_mean_err / float(n_samples),
        iterations_used=max_iters,
        used_scale_factorization=False,
    )
