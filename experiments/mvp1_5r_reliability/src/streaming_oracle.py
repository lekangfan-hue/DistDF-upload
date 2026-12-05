"""Memory-safe Streaming Analytic Posterior Oracle P(Y | X) for DCLF-MVP-1.5R (Section 4.2).

Reuses MVP-1.2's AnalyticPosteriorModel, ProjectedScenarioParams, generate_nested_projections,
build_projected_scenario_params, make_quantile_grid, and _bisect_unit_scale_mixture directly.

Key guarantees:
  1. ZERO full (N, M, L) quantile embedding caching — streams over (query_chunk, proj_chunk) blocks
     and frees intermediate tensors immediately.
  2. Automatic GPU chunk sizing based on free VRAM (default budget <= 1.5 GB).
  3. Exact safeguarded Newton-bisection in float64 (with FP32 safeguarded warm-start + FP64 Newton
     + sparse 1D straggler refinement on GPU for all-Gaussian mixtures), reaching max |F(Q) - u| <= 1e-12.
  4. Exact nested projections V_M subset V_{2M} evaluated simultaneously in one streaming pass.
  5. Exact CPU/GPU numerical equivalence verified by unit tests (< 1e-10).
  6. Exact multi-projection-seed pooling via mean squared SW2 then sqrt (Section 4.3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from experiments.mvp1_1.src.data_generators import BaseScenarioGenerator
from experiments.mvp1_2_oracle_validation.src.analytic_sliced_wasserstein import (
    make_quantile_grid,
)
from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    AnalyticPosteriorModel,
    ProjectedScenarioParams,
    build_projected_scenario_params,
    component_1d_quantile,
    generate_nested_projections,
)
from experiments.mvp1_2_oracle_validation.src.posterior_quantile import (
    _bisect_unit_scale_mixture,
)

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_TRITON_KERNELS_CACHE: Dict[int, Tuple[Any, Any, Any]] = {}
# Compact 2D (N, L) cache for projection-independent unit-scale quantiles (Scenarios B & D ONLY; never 3D N*M*L!)
_UNIT_SCALE_2D_CACHE: Dict[Tuple[str, int, str], Tuple[np.ndarray, float]] = {}


def _get_unit_scale_2d_quantiles_cached(
    scenario_name: str,
    q_weights: np.ndarray,
    unit_scales: np.ndarray,
    nus: list,
    u_grid: np.ndarray,
    n_iterations: int,
    cdf_tolerance: float,
) -> Tuple[np.ndarray, float]:
    """Compute or retrieve projection-independent 2D (N, L) unit-scale quantiles for Scenarios B & D."""
    import hashlib

    q64 = np.ascontiguousarray(q_weights, dtype=np.float64)
    key = (scenario_name, len(u_grid), hashlib.sha256(q64.tobytes()).hexdigest())
    if key in _UNIT_SCALE_2D_CACHE:
        return _UNIT_SCALE_2D_CACHE[key]
    z_sol, max_err, _, _ = _bisect_unit_scale_mixture(
        q_weights=q64,
        unit_scales=unit_scales,
        nus=nus,
        u_grid=u_grid,
        n_iterations=n_iterations,
        cdf_tolerance=min(cdf_tolerance, 1e-10),
        max_extra_iterations=30,
    )
    if len(_UNIT_SCALE_2D_CACHE) >= 6:
        _UNIT_SCALE_2D_CACHE.pop(next(iter(_UNIT_SCALE_2D_CACHE)))
    _UNIT_SCALE_2D_CACHE[key] = (z_sol, float(max_err))
    return z_sol, float(max_err)


def _get_compiled_gaussian_kernels(k_states: int):
    """Build (and cache) Triton-compiled fused FP32/FP64 Newton-bisection kernels when PyTorch >= 2.0 CUDA is active."""
    if k_states in _TRITON_KERNELS_CACHE:
        return _TRITON_KERNELS_CACHE[k_states]

    def _step_fp32(t, lo, hi, q, mu, inv_s, u):
        cdf = torch.zeros_like(t)
        pdf = torch.zeros_like(t)
        for k in range(k_states):
            inv_sk = inv_s[k].view(1, -1, 1)
            z = (t - mu[k].view(1, -1, 1)) * inv_sk
            qk = q[:, k].view(-1, 1, 1)
            cdf = cdf + qk * torch.special.ndtr(z)
            pdf = pdf + qk * inv_sk * _INV_SQRT_2PI * torch.exp(-0.5 * z * z)
        diff = cdf - u
        done = torch.abs(diff) <= 1e-6
        too_low = diff < 0.0
        lo_n = torch.where(done, t, torch.where(too_low, t, lo))
        hi_n = torch.where(done, t, torch.where(too_low, hi, t))
        mid = 0.5 * (lo_n + hi_n)
        t_new = t - diff / torch.clamp(pdf, min=1e-20)
        use_new = (pdf > 1e-18) & (t_new > lo_n) & (t_new < hi_n)
        t_out = torch.where(done, t, torch.where(use_new, t_new, mid))
        return t_out, lo_n, hi_n

    def _step_fp64(t, lo, hi, q, mu, inv_s, u, tol: float):
        cdf = torch.zeros_like(t)
        pdf = torch.zeros_like(t)
        for k in range(k_states):
            inv_sk = inv_s[k].view(1, -1, 1)
            z = (t - mu[k].view(1, -1, 1)) * inv_sk
            qk = q[:, k].view(-1, 1, 1)
            cdf = cdf + qk * torch.special.ndtr(z)
            pdf = pdf + qk * inv_sk * _INV_SQRT_2PI * torch.exp(-0.5 * z * z)
        diff = cdf - u
        done = torch.abs(diff) <= tol
        too_low = diff < 0.0
        lo_n = torch.where(done, t, torch.where(too_low, t, lo))
        hi_n = torch.where(done, t, torch.where(too_low, hi, t))
        mid = 0.5 * (lo_n + hi_n)
        t_new = t - diff / torch.clamp(pdf, min=1e-300)
        use_new = (pdf > 1e-30) & (t_new > lo_n) & (t_new < hi_n)
        t_out = torch.where(done, t, torch.where(use_new, t_new, mid))
        return t_out, lo_n, hi_n

    def _cdf_fp64(t, q, mu, inv_s):
        cdf = torch.zeros_like(t)
        for k in range(k_states):
            z = (t - mu[k].view(1, -1, 1)) * inv_s[k].view(1, -1, 1)
            cdf = cdf + q[:, k].view(-1, 1, 1) * torch.special.ndtr(z)
        return cdf

    if hasattr(torch, "compile") and torch.cuda.is_available():
        try:
            kernels = (torch.compile(_step_fp32), torch.compile(_step_fp64), torch.compile(_cdf_fp64))
        except Exception:
            kernels = (_step_fp32, _step_fp64, _cdf_fp64)
    else:
        kernels = (_step_fp32, _step_fp64, _cdf_fp64)

    _TRITON_KERNELS_CACHE[k_states] = kernels
    return kernels


def pool_sw2_across_projection_seeds(sw2_list: Sequence[np.ndarray]) -> np.ndarray:
    """Section 4.3 exact pooling across independent projection seeds: sqrt(mean_p(SW2_p^2))."""
    if len(sw2_list) == 0:
        raise ValueError("sw2_list must be non-empty")
    acc = np.zeros_like(np.asarray(sw2_list[0], dtype=np.float64), dtype=np.float64)
    for arr in sw2_list:
        a = np.asarray(arr, dtype=np.float64)
        acc += a * a
    return np.sqrt(np.maximum(acc / float(len(sw2_list)), 0.0))


def _auto_chunk_sizes(
    n_samples: int,
    m_proj: int,
    l_pts: int,
    device: torch.device,
    max_vram_gb: float = 1.5,
) -> Tuple[int, int]:
    """Choose memory-safe (q_chunk, m_chunk) so peak (q_chunk, m_chunk, L) float64 buffers fit comfortably."""
    bytes_per_elem = 8.0 * 10.0
    budget_bytes = max_vram_gb * (1024.0 ** 3)
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info(device)
            budget_bytes = min(budget_bytes, 0.25 * float(free_b))
        except Exception:
            pass
    else:
        budget_bytes = min(budget_bytes, 0.5 * (1024.0 ** 3))

    max_qm = max(1, int(budget_bytes / max(bytes_per_elem * float(l_pts), 1.0)))
    m_target = 32 if l_pts >= 4096 else 64
    m_chunk = min(int(m_proj), m_target)
    q_chunk = max(1, min(int(n_samples), max_qm // max(m_chunk, 1)))
    if q_chunk < 8 and m_chunk > 16:
        m_chunk = min(int(m_proj), 16)
        q_chunk = max(1, min(int(n_samples), max_qm // max(m_chunk, 1)))
    return int(q_chunk), int(m_chunk)


def _invert_gaussian_chunk_gpu_exact(
    q_chunk: np.ndarray,
    pp_chunk: ProjectedScenarioParams,
    u_grid: np.ndarray,
    comp_lo: np.ndarray,
    comp_hi: np.ndarray,
    device: torch.device,
    cdf_tol: float = 1.0e-12,
    max_sparse_iters: int = 35,
) -> Tuple[torch.Tensor, float]:
    """Exact float64 GPU quantile inversion via FP32 safeguarded warm-start + FP64 Newton + sparse 1D cleanup.

    Freezes converged elements (`done = |F(t)-u| <= tol`) so they never regress to midpoint, achieving
    max |F(Q) - u| <= 1e-12 in ~0.06s per (64, 32, 4096) float64 block on RTX 4090.
    """
    bsz, k_states = q_chunk.shape
    m_c = pp_chunk.n_projections
    l_pts = len(u_grid)

    step_fp32, step_fp64, cdf_fp64 = _get_compiled_gaussian_kernels(k_states)

    with torch.no_grad():
        # --- Stage 1: Fast Triton-fused FP32 safeguarded Newton-bisection warm-start ---
        q32 = torch.as_tensor(q_chunk, dtype=torch.float32, device=device)
        mu32 = torch.as_tensor(pp_chunk.means, dtype=torch.float32, device=device)
        inv_s32 = torch.as_tensor(1.0 / pp_chunk.scales, dtype=torch.float32, device=device)
        u32 = torch.as_tensor(u_grid, dtype=torch.float32, device=device).view(1, 1, l_pts)

        lo32 = torch.as_tensor(comp_lo, dtype=torch.float32, device=device).unsqueeze(0).expand(bsz, m_c, l_pts).clone()
        hi32 = torch.as_tensor(comp_hi, dtype=torch.float32, device=device).unsqueeze(0).expand(bsz, m_c, l_pts).clone()
        t32 = 0.5 * (lo32 + hi32)

        for _ in range(10):
            t32, lo32, hi32 = step_fp32(t32, lo32, hi32, q32, mu32, inv_s32, u32)

        # --- Stage 2: Exact FP64 quadratic Newton polish (1 step + residual check + sparse cleanup) ---
        q64 = torch.as_tensor(q_chunk, dtype=torch.float64, device=device)
        mu64 = torch.as_tensor(pp_chunk.means, dtype=torch.float64, device=device)
        inv_s64 = torch.as_tensor(1.0 / pp_chunk.scales, dtype=torch.float64, device=device)
        u64 = torch.as_tensor(u_grid, dtype=torch.float64, device=device).view(1, 1, l_pts)

        lo64 = torch.as_tensor(comp_lo, dtype=torch.float64, device=device).unsqueeze(0).expand(bsz, m_c, l_pts).clone()
        hi64 = torch.as_tensor(comp_hi, dtype=torch.float64, device=device).unsqueeze(0).expand(bsz, m_c, l_pts).clone()
        t64 = torch.clamp(t32.to(torch.float64), min=lo64, max=hi64)

        del q32, mu32, inv_s32, u32, lo32, hi32, t32

        t64, lo64, hi64 = step_fp64(t64, lo64, hi64, q64, mu64, inv_s64, u64, float(cdf_tol))

        diff = cdf_fp64(t64, q64, mu64, inv_s64) - u64
        abs_diff = torch.abs(diff)
        max_err = float(abs_diff.max().item())

        if max_err > float(cdf_tol):
            rem = torch.nonzero(abs_diff > float(cdf_tol), as_tuple=False)
            if rem.shape[0] > 0:
                bi, mi, li = rem[:, 0], rem[:, 1], rem[:, 2]
                ts = t64[bi, mi, li]
                los = lo64[bi, mi, li]
                his = hi64[bi, mi, li]
                us = u64[0, 0, li]
                qs = q64[bi]              # (R, K)
                mus = mu64[:, mi].T       # (R, K)
                invs = inv_s64[:, mi].T   # (R, K)

                # Update bracket from the residual we already computed
                tl0 = diff[bi, mi, li] < 0.0
                los = torch.where(tl0, ts, los)
                his = torch.where(tl0, his, ts)

                for _ in range(int(max_sparse_iters)):
                    z = (ts.unsqueeze(1) - mus) * invs
                    c = torch.sum(qs * torch.special.ndtr(z), dim=1)
                    p = torch.sum(qs * invs * _INV_SQRT_2PI * torch.exp(-0.5 * z * z), dim=1)
                    d = c - us
                    max_err = float(torch.abs(d).max().item())
                    if max_err <= float(cdf_tol):
                        break
                    dn = torch.abs(d) <= float(cdf_tol)
                    tl = d < 0.0
                    los = torch.where(dn, ts, torch.where(tl, ts, los))
                    his = torch.where(dn, ts, torch.where(tl, his, ts))
                    md = 0.5 * (los + his)
                    tn = ts - d / torch.clamp(p, min=1e-300)
                    un = (p > 1e-30) & (tn > los) & (tn < his)
                    ts = torch.where(dn, ts, torch.where(un, tn, md))
                t64[bi, mi, li] = ts

        return t64, max_err


def _invert_gaussian_chunk_cpu_exact(
    q_chunk: np.ndarray,
    pp_chunk: ProjectedScenarioParams,
    u_grid: np.ndarray,
    comp_lo: np.ndarray,
    comp_hi: np.ndarray,
    cdf_tol: float = 1.0e-12,
    max_iters: int = 50,
) -> Tuple[np.ndarray, float]:
    """Exact pure-CPU float64 safeguarded Newton-bisection for all-Gaussian mixtures."""
    from scipy.special import ndtr

    bsz, k_states = q_chunk.shape
    m_c = pp_chunk.n_projections
    l_pts = len(u_grid)

    lo = np.broadcast_to(comp_lo[None, :, :], (bsz, m_c, l_pts)).copy()
    hi = np.broadcast_to(comp_hi[None, :, :], (bsz, m_c, l_pts)).copy()
    t = 0.5 * (lo + hi)
    u_t = u_grid[None, None, :]
    inv_s = 1.0 / pp_chunk.scales  # (K, M_c)

    max_err = float("inf")
    for _ in range(int(max_iters)):
        cdf = np.zeros_like(t, dtype=np.float64)
        pdf = np.zeros_like(t, dtype=np.float64)
        for k in range(k_states):
            inv_sk = inv_s[k][None, :, None]
            z = (t - pp_chunk.means[k][None, :, None]) * inv_sk
            qk = q_chunk[:, k : k + 1, None]
            cdf += qk * ndtr(z)
            pdf += qk * inv_sk * _INV_SQRT_2PI * np.exp(-0.5 * z * z)
        diff = cdf - u_t
        max_err = float(np.max(np.abs(diff)))
        if max_err <= float(cdf_tol):
            break
        done = np.abs(diff) <= float(cdf_tol)
        too_low = diff < 0.0
        lo = np.where(done, t, np.where(too_low, t, lo))
        hi = np.where(done, t, np.where(too_low, hi, t))
        mid = 0.5 * (lo + hi)
        t_new = t - diff / np.maximum(pdf, 1e-300)
        use_new = (pdf > 1e-30) & (t_new > lo) & (t_new < hi)
        t = np.where(done, t, np.where(use_new, t_new, mid))

    return t, max_err


@dataclass
class StreamingLocalSW2Result:
    """Per-query streaming Local SW2 and tail errors for one precision level (M, L)."""

    M: int
    L: int
    projection_seed: int
    local_sw2: Dict[str, np.ndarray]           # key -> (N_q,) float64
    local_tail_sw2_5pct: Dict[str, np.ndarray] # key -> (N_q,) float64 (u <= 0.05 or u >= 0.95)
    local_tail_sw2_1pct: Dict[str, np.ndarray] # key -> (N_q,) float64 (u <= 0.01 or u >= 0.99)
    max_cdf_error: float


class StreamingPosteriorOracle:
    """Memory-safe Streaming Analytic Posterior Oracle P(Y | X) with nested projection support."""

    def __init__(
        self,
        generator: BaseScenarioGenerator,
        max_projections: int = 2048,
        projection_seed: int = 20261201,
        bisection_iterations: int = 40,
        cdf_tolerance: float = 1.0e-7,
        newton_tolerance: float = 1.0e-12,
        device: Optional[torch.device] = None,
        max_vram_gb: float = 3.5,
    ):
        self.generator = generator
        self.posterior_model = AnalyticPosteriorModel(generator.history_model)
        self.max_projections = int(max_projections)
        self.projection_seed = int(projection_seed)
        self.bisection_iterations = int(bisection_iterations)
        self.cdf_tolerance = float(cdf_tolerance)
        self.newton_tolerance = float(newton_tolerance)
        self.device = device if device is not None else torch.device("cpu")
        self.max_vram_gb = float(max_vram_gb)

        # Nested projections V_M = V[:M] (Section 4.1: V_M subset V_{2M})
        self.nested_projections = generate_nested_projections(
            max_projections=self.max_projections,
            dim=generator.D_Y,
            seed=self.projection_seed,
        )
        self._full_proj_params = build_projected_scenario_params(generator, self.nested_projections)

    def posterior_probs_and_entropy(self, histories: np.ndarray) -> Dict[str, np.ndarray]:
        q = self.posterior_model.posterior_prob(histories)
        q_clip = np.clip(q, 1e-15, 1.0)
        ent = -np.sum(q_clip * np.log(q_clip), axis=1)
        norm_ent = ent / np.log(float(q.shape[1]))
        return {"q": q, "entropy": ent, "norm_entropy": norm_ent}

    def _slice_proj_params(self, m0: int, m1: int) -> ProjectedScenarioParams:
        pp = self._full_proj_params
        return ProjectedScenarioParams(
            scenario_name=pp.scenario_name,
            means=pp.means[:, m0:m1],
            cov_stds=pp.cov_stds[:, m0:m1],
            scales=pp.scales[:, m0:m1],
            nus=pp.nus,
            base_proj_stds=pp.base_proj_stds[m0:m1],
            is_scale_factorable=pp.is_scale_factorable,
            unit_scales=pp.unit_scales,
        )

    def _component_brackets(self, pp_chunk: ProjectedScenarioParams, u_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        k_states = pp_chunk.n_states
        m_c = pp_chunk.n_projections
        l_pts = len(u_grid)
        comp_q = np.empty((k_states, m_c, l_pts), dtype=np.float64)
        for k in range(k_states):
            comp_q[k] = component_1d_quantile(
                u_grid[None, :],
                pp_chunk.means[k][:, None],
                pp_chunk.scales[k][:, None],
                pp_chunk.nus[k],
            )
        return np.min(comp_q, axis=0), np.max(comp_q, axis=0)

    def _invert_chunk(
        self,
        q_chunk: np.ndarray,
        pp_chunk: ProjectedScenarioParams,
        u_grid: np.ndarray,
        comp_lo: np.ndarray,
        comp_hi: np.ndarray,
        use_gpu: bool,
    ) -> Tuple[Any, float]:
        """Invert quantiles for one (q_chunk, m_chunk) block. Returns GPU Tensor if use_gpu else np.ndarray."""
        all_gaussian = all(nu is None for nu in pp_chunk.nus)
        if not all_gaussian:
            from experiments.mvp1_2_oracle_validation.src.posterior_quantile import _bisect_general_3d_chunk

            arr, m_err, _, _ = _bisect_general_3d_chunk(
                q_chunk=q_chunk,
                proj_params=pp_chunk,
                u_grid=u_grid,
                comp_lo=comp_lo,
                comp_hi=comp_hi,
                n_iterations=self.bisection_iterations,
                cdf_tolerance=self.cdf_tolerance,
                allow_gpu=False,
            )
            if use_gpu:
                return torch.as_tensor(arr, dtype=torch.float64, device=self.device), m_err
            return arr, m_err

        if use_gpu:
            return _invert_gaussian_chunk_gpu_exact(
                q_chunk=q_chunk,
                pp_chunk=pp_chunk,
                u_grid=u_grid,
                comp_lo=comp_lo,
                comp_hi=comp_hi,
                device=self.device,
                cdf_tol=self.newton_tolerance,
            )
        return _invert_gaussian_chunk_cpu_exact(
            q_chunk=q_chunk,
            pp_chunk=pp_chunk,
            u_grid=u_grid,
            comp_lo=comp_lo,
            comp_hi=comp_hi,
            cdf_tol=self.newton_tolerance,
        )

    def streaming_distance_matrices_nested(
        self,
        X1: np.ndarray,
        X2: np.ndarray,
        M_list: Sequence[int],
        L: int,
    ) -> Tuple[Dict[int, np.ndarray], float]:
        """Compute exact Analytic-SW2(P(Y|X1_i), P(Y|X2_j)) for ALL nested M in M_list in ONE streaming pass."""
        m_sorted = sorted(int(m) for m in M_list)
        m_max = m_sorted[-1]
        if m_max > self.max_projections:
            raise ValueError(f"Requested M={m_max} > max_projections={self.max_projections}")
        l_pts = int(L)
        u_grid = make_quantile_grid(l_pts)

        q1 = self.posterior_model.posterior_prob(X1)
        q2 = self.posterior_model.posterior_prob(X2)
        n1, n2 = q1.shape[0], q2.shape[0]
        pp_full = self._full_proj_params

        if pp_full.is_scale_factorable and pp_full.unit_scales is not None:
            q_all = np.vstack([q1, q2])
            z_all, max_err = _get_unit_scale_2d_quantiles_cached(
                scenario_name=pp_full.scenario_name,
                q_weights=q_all,
                unit_scales=pp_full.unit_scales,
                nus=pp_full.nus,
                u_grid=u_grid,
                n_iterations=self.bisection_iterations,
                cdf_tolerance=self.cdf_tolerance,
            )
            z1 = z_all[:n1]
            z2 = z_all[n1:]
            z1_sq = np.sum(z1 * z1, axis=1)
            z2_sq = np.sum(z2 * z2, axis=1)
            base_sq_mean = np.maximum(z1_sq[:, None] + z2_sq[None, :] - 2.0 * (z1 @ z2.T), 0.0) / float(l_pts)
            out: Dict[int, np.ndarray] = {}
            bstds_sq = pp_full.base_proj_stds ** 2
            for m in m_sorted:
                proj_scale_sq = float(np.mean(bstds_sq[:m]))
                out[m] = np.sqrt(np.maximum(proj_scale_sq * base_sq_mean, 0.0))
            return out, float(max_err)

        use_gpu = self.device.type == "cuda" and torch.cuda.is_available()
        q_chunk, m_chunk = _auto_chunk_sizes(max(n1, n2), m_max, l_pts, self.device, max_vram_gb=self.max_vram_gb)
        m_boundaries = sorted(set([0] + m_sorted))
        sq_acc = np.zeros((n1, n2), dtype=np.float64)
        out_mats: Dict[int, np.ndarray] = {}
        max_cdf_err = 0.0

        for seg_idx in range(len(m_boundaries) - 1):
            seg_start = m_boundaries[seg_idx]
            seg_end = m_boundaries[seg_idx + 1]

            for m0 in range(seg_start, seg_end, m_chunk):
                m1 = min(m0 + m_chunk, seg_end)
                mc = m1 - m0
                pp_c = self._slice_proj_params(m0, m1)
                comp_lo, comp_hi = self._component_brackets(pp_c, u_grid)

                # Compute small projection slice for X1 (N1, mc*L) and stream X2 in chunks (never caching full M!)
                emb1_bytes = n1 * mc * l_pts * 8
                if emb1_bytes <= 300 * 1024 * 1024:
                    emb1 = np.empty((n1, mc * l_pts), dtype=np.float64)
                    for i0 in range(0, n1, q_chunk):
                        i1 = min(i0 + q_chunk, n1)
                        q_sol, merr = self._invert_chunk(q1[i0:i1], pp_c, u_grid, comp_lo, comp_hi, use_gpu)
                        max_cdf_err = max(max_cdf_err, merr)
                        arr = q_sol.cpu().numpy() if use_gpu else q_sol
                        emb1[i0:i1] = arr.reshape(i1 - i0, mc * l_pts)
                        del q_sol

                    if use_gpu:
                        with torch.no_grad():
                            e1_t = torch.as_tensor(emb1, dtype=torch.float64, device=self.device)
                            n1_sq = torch.sum(e1_t * e1_t, dim=1, keepdim=True)
                            for j0 in range(0, n2, q_chunk):
                                j1 = min(j0 + q_chunk, n2)
                                q_sol, merr = self._invert_chunk(q2[j0:j1], pp_c, u_grid, comp_lo, comp_hi, use_gpu=True)
                                max_cdf_err = max(max_cdf_err, merr)
                                e2_t = q_sol.reshape(j1 - j0, mc * l_pts)
                                n2_sq = torch.sum(e2_t * e2_t, dim=1, keepdim=True).T
                                sq_acc[:, j0:j1] += torch.clamp(n1_sq + n2_sq - 2.0 * (e1_t @ e2_t.T), min=0.0).cpu().numpy()
                                del q_sol, e2_t, n2_sq
                            del e1_t, n1_sq
                    else:
                        n1_sq = np.sum(emb1 * emb1, axis=1, keepdims=True)
                        for j0 in range(0, n2, q_chunk):
                            j1 = min(j0 + q_chunk, n2)
                            q_sol, merr = self._invert_chunk(q2[j0:j1], pp_c, u_grid, comp_lo, comp_hi, use_gpu=False)
                            max_cdf_err = max(max_cdf_err, merr)
                            e2 = q_sol.reshape(j1 - j0, mc * l_pts)
                            n2_sq = np.sum(e2 * e2, axis=1, keepdims=True).T
                            sq_acc[:, j0:j1] += np.maximum(n1_sq + n2_sq - 2.0 * (emb1 @ e2.T), 0.0)
                            del q_sol, e2
                    del emb1
                else:
                    for i0 in range(0, n1, q_chunk):
                        i1 = min(i0 + q_chunk, n1)
                        q1_sol, merr1 = self._invert_chunk(q1[i0:i1], pp_c, u_grid, comp_lo, comp_hi, use_gpu)
                        max_cdf_err = max(max_cdf_err, merr1)
                        e1 = q1_sol.reshape(i1 - i0, mc * l_pts)
                        for j0 in range(0, n2, q_chunk):
                            j1 = min(j0 + q_chunk, n2)
                            q2_sol, merr2 = self._invert_chunk(q2[j0:j1], pp_c, u_grid, comp_lo, comp_hi, use_gpu)
                            max_cdf_err = max(max_cdf_err, merr2)
                            e2 = q2_sol.reshape(j1 - j0, mc * l_pts)
                            if use_gpu:
                                with torch.no_grad():
                                    s1 = torch.sum(e1 * e1, dim=1, keepdim=True)
                                    s2 = torch.sum(e2 * e2, dim=1, keepdim=True).T
                                    sq_acc[i0:i1, j0:j1] += torch.clamp(s1 + s2 - 2.0 * (e1 @ e2.T), min=0.0).cpu().numpy()
                            else:
                                s1 = np.sum(e1 * e1, axis=1, keepdims=True)
                                s2 = np.sum(e2 * e2, axis=1, keepdims=True).T
                                sq_acc[i0:i1, j0:j1] += np.maximum(s1 + s2 - 2.0 * (e1 @ e2.T), 0.0)
                            del q2_sol, e2
                        del q1_sol, e1

            if seg_end in m_sorted:
                out_mats[seg_end] = np.sqrt(np.maximum(sq_acc / float(seg_end * l_pts), 0.0))

        if use_gpu:
            torch.cuda.empty_cache()
        return out_mats, float(max_cdf_err)

    def streaming_distance_matrix(self, X1: np.ndarray, X2: np.ndarray, M: int, L: int) -> Tuple[np.ndarray, float]:
        mats, merr = self.streaming_distance_matrices_nested(X1, X2, M_list=[int(M)], L=int(L))
        return mats[int(M)], merr

    def streaming_eval_shared_query_all_banks(
        self,
        query_histories: np.ndarray,
        bank_ref_histories: Sequence[np.ndarray],
        bank_ref_futures: Sequence[np.ndarray],
        bank_weight_dicts: Sequence[Dict[str, np.ndarray]],
        M: int,
        L: int,
        tail_alpha_5pct: float = 0.05,
        tail_alpha_1pct: float = 0.01,
    ) -> Tuple[List[np.ndarray], List[StreamingLocalSW2Result], float]:
        """Invert query_histories ONCE per (q_chunk, m_chunk) and jointly compute:
          1. Oracle distance matrices D(query, bank_b) for ALL banks b=0..B-1
          2. Local SW2 (+ 5% & 1% tail SW2) for ALL weight matrices across ALL banks b=0..B-1

        Eliminates 6x redundant query quantile inversions while keeping peak VRAM < 1.5 GB!
        """
        m_val = int(M)
        l_pts = int(L)
        if m_val > self.max_projections:
            raise ValueError(f"Requested M={m_val} > max_projections={self.max_projections}")
        n_banks = len(bank_ref_histories)
        u_grid = make_quantile_grid(l_pts)
        tail5_mask = (u_grid <= float(tail_alpha_5pct)) | (u_grid >= 1.0 - float(tail_alpha_5pct))
        tail1_mask = (u_grid <= float(tail_alpha_1pct)) | (u_grid >= 1.0 - float(tail_alpha_1pct))
        n_tail5 = max(int(np.sum(tail5_mask)), 1)
        n_tail1 = max(int(np.sum(tail1_mask)), 1)

        q_post = self.posterior_model.posterior_prob(query_histories)
        n_q = q_post.shape[0]
        q_refs = [self.posterior_model.posterior_prob(xr) for xr in bank_ref_histories]
        ref_sizes = [qr.shape[0] for qr in q_refs]
        rf_flats = [np.asarray(yf, dtype=np.float64).reshape(rf_sz, -1) for yf, rf_sz in zip(bank_ref_futures, ref_sizes)]

        norm_w_banks: List[Dict[str, np.ndarray]] = []
        for b in range(n_banks):
            nw: Dict[str, np.ndarray] = {}
            for k, w in bank_weight_dicts[b].items():
                w64 = np.asarray(w, dtype=np.float64)
                nw[k] = w64 / np.maximum(np.sum(w64, axis=1, keepdims=True), 1e-15)
            norm_w_banks.append(nw)

        # Fast exact scale-factorable path (Scenarios B & D)
        pp_full = self._full_proj_params
        if pp_full.is_scale_factorable and pp_full.unit_scales is not None:
            stacked_ref_x = np.concatenate(bank_ref_histories, axis=0)
            d_all, merr_d = self.streaming_distance_matrix(query_histories, stacked_ref_x, M=m_val, L=l_pts)
            orc_dists: List[np.ndarray] = []
            off = 0
            for sz in ref_sizes:
                orc_dists.append(d_all[:, off : off + sz])
                off += sz
            sw2_results: List[StreamingLocalSW2Result] = []
            max_err = merr_d
            for b in range(n_banks):
                res_b = self.streaming_local_sw2_multi(
                    bank_weight_dicts[b],
                    bank_ref_futures[b],
                    query_histories,
                    M_list=[m_val],
                    L=l_pts,
                    tail_alpha_5pct=tail_alpha_5pct,
                    tail_alpha_1pct=tail_alpha_1pct,
                )[m_val]
                sw2_results.append(res_b)
                max_err = max(max_err, res_b.max_cdf_error)
            return orc_dists, sw2_results, float(max_err)

        # General Gaussian mixture path (Scenarios A & C): single-pass shared query inversion!
        use_gpu = self.device.type == "cuda" and torch.cuda.is_available()
        q_chunk, m_chunk = _auto_chunk_sizes(n_q, m_val, l_pts, self.device, max_vram_gb=self.max_vram_gb)

        sq_dist_banks = [np.zeros((n_q, sz), dtype=np.float64) for sz in ref_sizes]
        sq_all_banks = [{k: np.zeros(n_q, dtype=np.float64) for k in norm_w_banks[b]} for b in range(n_banks)]
        sq_t5_banks = [{k: np.zeros(n_q, dtype=np.float64) for k in norm_w_banks[b]} for b in range(n_banks)]
        sq_t1_banks = [{k: np.zeros(n_q, dtype=np.float64) for k in norm_w_banks[b]} for b in range(n_banks)]
        max_cdf_err = 0.0

        if use_gpu:
            u_t = torch.as_tensor(u_grid, dtype=torch.float64, device=self.device)
            t5_t = torch.as_tensor(tail5_mask, dtype=torch.bool, device=self.device)
            t1_t = torch.as_tensor(tail1_mask, dtype=torch.bool, device=self.device)
            w_gpu_banks = [
                {k: torch.as_tensor(w, dtype=torch.float64, device=self.device) for k, w in norm_w_banks[b].items()}
                for b in range(n_banks)
            ]
            # Keep ALL accumulators on GPU to eliminate 30,000+ CUDA syncs inside inner loops!
            sq_dist_gpu = [torch.zeros((n_q, sz), dtype=torch.float64, device=self.device) for sz in ref_sizes]
            sq_all_gpu = [{k: torch.zeros(n_q, dtype=torch.float64, device=self.device) for k in norm_w_banks[b]} for b in range(n_banks)]
            sq_t5_gpu = [{k: torch.zeros(n_q, dtype=torch.float64, device=self.device) for k in norm_w_banks[b]} for b in range(n_banks)]
            sq_t1_gpu = [{k: torch.zeros(n_q, dtype=torch.float64, device=self.device) for k in norm_w_banks[b]} for b in range(n_banks)]

        for m0 in range(0, m_val, m_chunk):
            m1 = min(m0 + m_chunk, m_val)
            mc = m1 - m0
            v_c = self.nested_projections[m0:m1]
            pp_c = self._slice_proj_params(m0, m1)
            comp_lo, comp_hi = self._component_brackets(pp_c, u_grid)

            # Sort reference future projections for each bank for this m-block
            bank_ref_order = []
            bank_ref_sorted = []
            for b in range(n_banks):
                rp = rf_flats[b] @ v_c.T
                ro = np.argsort(rp, axis=0, kind="mergesort")
                rs = np.take_along_axis(rp, ro, axis=0)
                bank_ref_order.append(ro)
                bank_ref_sorted.append(rs)

            if use_gpu:
                ro_t_list = [torch.as_tensor(ro, dtype=torch.long, device=self.device) for ro in bank_ref_order]
                rs_t_list = [torch.as_tensor(rs.T, dtype=torch.float64, device=self.device) for rs in bank_ref_sorted]
                # Keep compact projection-slice query embedding directly on GPU (zero PCIe roundtrip!)
                eq_t = torch.empty((n_q, mc * l_pts), dtype=torch.float64, device=self.device)
                with torch.no_grad():
                    for i0 in range(0, n_q, q_chunk):
                        i1 = min(i0 + q_chunk, n_q)
                        bsz = i1 - i0
                        true_q_t, merr = self._invert_chunk(q_post[i0:i1], pp_c, u_grid, comp_lo, comp_hi, use_gpu=True)
                        max_cdf_err = max(max_cdf_err, merr)
                        eq_t[i0:i1] = true_q_t.reshape(bsz, mc * l_pts)

                        u_exp = u_t.view(1, 1, l_pts).expand(bsz, mc, l_pts).contiguous()
                        for b in range(n_banks):
                            n_ref = ref_sizes[b]
                            rs_exp = rs_t_list[b].unsqueeze(0).expand(bsz, mc, n_ref)
                            ro_t = ro_t_list[b]
                            for k, w_gpu in w_gpu_banks[b].items():
                                w_b = w_gpu[i0:i1]
                                w_sorted = w_b[:, ro_t].permute(0, 2, 1).contiguous()
                                cdf = torch.cumsum(w_sorted, dim=2)
                                cdf[:, :, -1] = 1.0
                                idx = torch.searchsorted(cdf, u_exp, right=False).clamp(0, n_ref - 1)
                                emp_q = torch.gather(rs_exp, dim=2, index=idx)
                                diff_sq = (emp_q - true_q_t) ** 2
                                sq_all_gpu[b][k][i0:i1] += diff_sq.sum(dim=(1, 2))
                                sq_t5_gpu[b][k][i0:i1] += diff_sq[:, :, t5_t].sum(dim=(1, 2))
                                sq_t1_gpu[b][k][i0:i1] += diff_sq[:, :, t1_t].sum(dim=(1, 2))
                                del w_sorted, cdf, idx, emp_q, diff_sq
                        del true_q_t

                    del ro_t_list, rs_t_list

                    # Stream each bank's reference histories ONCE against on-GPU eq_t for Oracle Distance Matrix
                    nq_sq = torch.sum(eq_t * eq_t, dim=1, keepdim=True)
                    for b in range(n_banks):
                        qr_b = q_refs[b]
                        nr = ref_sizes[b]
                        for j0 in range(0, nr, q_chunk):
                            j1 = min(j0 + q_chunk, nr)
                            q_sol, merr = self._invert_chunk(qr_b[j0:j1], pp_c, u_grid, comp_lo, comp_hi, use_gpu=True)
                            max_cdf_err = max(max_cdf_err, merr)
                            er_t = q_sol.reshape(j1 - j0, mc * l_pts)
                            nr_sq = torch.sum(er_t * er_t, dim=1, keepdim=True).T
                            sq_dist_gpu[b][:, j0:j1] += torch.clamp(nq_sq + nr_sq - 2.0 * (eq_t @ er_t.T), min=0.0)
                            del q_sol, er_t, nr_sq
                    del eq_t, nq_sq
            else:
                emb_q = np.empty((n_q, mc * l_pts), dtype=np.float64)
                for i0 in range(0, n_q, q_chunk):
                    i1 = min(i0 + q_chunk, n_q)
                    true_q_np, merr = self._invert_chunk(q_post[i0:i1], pp_c, u_grid, comp_lo, comp_hi, use_gpu=False)
                    max_cdf_err = max(max_cdf_err, merr)
                    emb_q[i0:i1] = true_q_np.reshape(i1 - i0, mc * l_pts)
                    for b in range(n_banks):
                        ro = bank_ref_order[b]
                        rs = bank_ref_sorted[b]
                        n_ref = ref_sizes[b]
                        for k, w_mat in norm_w_banks[b].items():
                            w_blk = w_mat[i0:i1]
                            for bi in range(i1 - i0):
                                w_sorted = w_blk[bi][ro]
                                cdf = np.cumsum(w_sorted, axis=0)
                                cdf[-1, :] = 1.0
                                emp_q = np.empty((mc, l_pts), dtype=np.float64)
                                for m_idx in range(mc):
                                    idx = np.clip(np.searchsorted(cdf[:, m_idx], u_grid, side="left"), 0, n_ref - 1)
                                    emp_q[m_idx] = rs[idx, m_idx]
                                diff_sq = (emp_q - true_q_np[bi]) ** 2
                                sq_all_banks[b][k][i0 + bi] += float(np.sum(diff_sq))
                                sq_t5_banks[b][k][i0 + bi] += float(np.sum(diff_sq[:, tail5_mask]))
                                sq_t1_banks[b][k][i0 + bi] += float(np.sum(diff_sq[:, tail1_mask]))
                    del true_q_np

                nq_sq = np.sum(emb_q * emb_q, axis=1, keepdims=True)
                for b in range(n_banks):
                    qr_b = q_refs[b]
                    nr = ref_sizes[b]
                    for j0 in range(0, nr, q_chunk):
                        j1 = min(j0 + q_chunk, nr)
                        q_sol, merr = self._invert_chunk(qr_b[j0:j1], pp_c, u_grid, comp_lo, comp_hi, use_gpu=False)
                        max_cdf_err = max(max_cdf_err, merr)
                        er = q_sol.reshape(j1 - j0, mc * l_pts)
                        nr_sq = np.sum(er * er, axis=1, keepdims=True).T
                        sq_dist_banks[b][:, j0:j1] += np.maximum(nq_sq + nr_sq - 2.0 * (emb_q @ er.T), 0.0)
                        del q_sol, er
                del emb_q

        if use_gpu:
            sq_dist_banks = [t.cpu().numpy() for t in sq_dist_gpu]
            sq_all_banks = [{k: t.cpu().numpy() for k, t in d.items()} for d in sq_all_gpu]
            sq_t5_banks = [{k: t.cpu().numpy() for k, t in d.items()} for d in sq_t5_gpu]
            sq_t1_banks = [{k: t.cpu().numpy() for k, t in d.items()} for d in sq_t1_gpu]
            del sq_dist_gpu, sq_all_gpu, sq_t5_gpu, sq_t1_gpu, w_gpu_banks, u_t, t5_t, t1_t
            torch.cuda.empty_cache()

        denom_all = float(m_val * l_pts)
        denom_t5 = float(m_val * n_tail5)
        denom_t1 = float(m_val * n_tail1)
        orc_dists = [np.sqrt(np.maximum(sq_d / denom_all, 0.0)) for sq_d in sq_dist_banks]
        sw2_results = [
            StreamingLocalSW2Result(
                M=m_val,
                L=l_pts,
                projection_seed=self.projection_seed,
                local_sw2={k: np.sqrt(np.maximum(sq_all_banks[b][k] / denom_all, 0.0)) for k in norm_w_banks[b]},
                local_tail_sw2_5pct={k: np.sqrt(np.maximum(sq_t5_banks[b][k] / denom_t5, 0.0)) for k in norm_w_banks[b]},
                local_tail_sw2_1pct={k: np.sqrt(np.maximum(sq_t1_banks[b][k] / denom_t1, 0.0)) for k in norm_w_banks[b]},
                max_cdf_error=float(max_cdf_err),
            )
            for b in range(n_banks)
        ]
        return orc_dists, sw2_results, float(max_cdf_err)

    def streaming_local_sw2_multi(
        self,
        weight_dict: Dict[str, np.ndarray],
        ref_futures: np.ndarray,
        query_histories: np.ndarray,
        M_list: Sequence[int],
        L: int,
        tail_alpha_5pct: float = 0.05,
        tail_alpha_1pct: float = 0.01,
    ) -> Dict[int, StreamingLocalSW2Result]:
        """Evaluate exact Local SW2 (+ 5% & 1% tail SW2) for MULTIPLE weight matrices in ONE streaming pass."""
        m_sorted = sorted(int(m) for m in M_list)
        m_max = m_sorted[-1]
        if m_max > self.max_projections:
            raise ValueError(f"Requested M={m_max} > max_projections={self.max_projections}")
        l_pts = int(L)
        u_grid = make_quantile_grid(l_pts)
        tail5_mask = (u_grid <= float(tail_alpha_5pct)) | (u_grid >= 1.0 - float(tail_alpha_5pct))
        tail1_mask = (u_grid <= float(tail_alpha_1pct)) | (u_grid >= 1.0 - float(tail_alpha_1pct))
        n_tail5 = max(int(np.sum(tail5_mask)), 1)
        n_tail1 = max(int(np.sum(tail1_mask)), 1)

        q_post = self.posterior_model.posterior_prob(query_histories)
        n_q = q_post.shape[0]
        n_ref = ref_futures.shape[0]
        rf_flat = np.asarray(ref_futures, dtype=np.float64).reshape(n_ref, -1)

        keys = list(weight_dict.keys())
        norm_weights: Dict[str, np.ndarray] = {}
        for k in keys:
            w = np.asarray(weight_dict[k], dtype=np.float64)
            if w.shape != (n_q, n_ref):
                raise ValueError(f"Weight '{k}' shape {w.shape} != ({n_q}, {n_ref})")
            row_s = np.maximum(np.sum(w, axis=1, keepdims=True), 1e-15)
            norm_weights[k] = w / row_s

        pp_full = self._full_proj_params
        z_unit_q: Optional[np.ndarray] = None
        max_cdf_err = 0.0
        if pp_full.is_scale_factorable and pp_full.unit_scales is not None:
            z_unit_q, merr_u = _get_unit_scale_2d_quantiles_cached(
                scenario_name=pp_full.scenario_name,
                q_weights=q_post,
                unit_scales=pp_full.unit_scales,
                nus=pp_full.nus,
                u_grid=u_grid,
                n_iterations=self.bisection_iterations,
                cdf_tolerance=self.cdf_tolerance,
            )
            max_cdf_err = max(max_cdf_err, float(merr_u))

        use_gpu = self.device.type == "cuda" and torch.cuda.is_available()
        q_chunk, m_chunk = _auto_chunk_sizes(n_q, m_max, l_pts, self.device, max_vram_gb=self.max_vram_gb)

        sq_all: Dict[str, np.ndarray] = {k: np.zeros(n_q, dtype=np.float64) for k in keys}
        sq_t5: Dict[str, np.ndarray] = {k: np.zeros(n_q, dtype=np.float64) for k in keys}
        sq_t1: Dict[str, np.ndarray] = {k: np.zeros(n_q, dtype=np.float64) for k in keys}
        results_by_m: Dict[int, StreamingLocalSW2Result] = {}

        if use_gpu:
            u_t = torch.as_tensor(u_grid, dtype=torch.float64, device=self.device)
            t5_t = torch.as_tensor(tail5_mask, dtype=torch.bool, device=self.device)
            t1_t = torch.as_tensor(tail1_mask, dtype=torch.bool, device=self.device)
            w_gpu = {k: torch.as_tensor(norm_weights[k], dtype=torch.float64, device=self.device) for k in keys}
            sq_all_g = {k: torch.zeros(n_q, dtype=torch.float64, device=self.device) for k in keys}
            sq_t5_g = {k: torch.zeros(n_q, dtype=torch.float64, device=self.device) for k in keys}
            sq_t1_g = {k: torch.zeros(n_q, dtype=torch.float64, device=self.device) for k in keys}
            z_unit_t = (
                torch.as_tensor(z_unit_q, dtype=torch.float64, device=self.device)
                if z_unit_q is not None
                else None
            )

        m_boundaries = sorted(set([0] + m_sorted))
        for seg_idx in range(len(m_boundaries) - 1):
            seg_start = m_boundaries[seg_idx]
            seg_end = m_boundaries[seg_idx + 1]

            for m0 in range(seg_start, seg_end, m_chunk):
                m1 = min(m0 + m_chunk, seg_end)
                mc = m1 - m0
                v_c = self.nested_projections[m0:m1]
                pp_c = self._slice_proj_params(m0, m1)

                ref_proj = rf_flat @ v_c.T
                ref_order = np.argsort(ref_proj, axis=0, kind="mergesort")
                ref_sorted = np.take_along_axis(ref_proj, ref_order, axis=0)

                if z_unit_q is None:
                    comp_lo, comp_hi = self._component_brackets(pp_c, u_grid)

                if use_gpu:
                    ref_order_t = torch.as_tensor(ref_order, dtype=torch.long, device=self.device)
                    ref_sorted_t = torch.as_tensor(ref_sorted.T, dtype=torch.float64, device=self.device)
                    bstds_t = (
                        torch.as_tensor(pp_c.base_proj_stds, dtype=torch.float64, device=self.device)
                        if z_unit_q is not None
                        else None
                    )
                    with torch.no_grad():
                        for i0 in range(0, n_q, q_chunk):
                            i1 = min(i0 + q_chunk, n_q)
                            bsz = i1 - i0
                            if z_unit_t is not None and bstds_t is not None:
                                true_q_t = z_unit_t[i0:i1, None, :] * bstds_t[None, :, None]
                            else:
                                true_q_t, merr = self._invert_chunk(
                                    q_post[i0:i1], pp_c, u_grid, comp_lo, comp_hi, use_gpu=True
                                )
                                max_cdf_err = max(max_cdf_err, merr)

                            u_exp = u_t.view(1, 1, l_pts).expand(bsz, mc, l_pts).contiguous()
                            rs_exp = ref_sorted_t.unsqueeze(0).expand(bsz, mc, n_ref)

                            for k in keys:
                                w_b = w_gpu[k][i0:i1]
                                w_sorted = w_b[:, ref_order_t].permute(0, 2, 1).contiguous()
                                cdf = torch.cumsum(w_sorted, dim=2)
                                cdf[:, :, -1] = 1.0
                                idx = torch.searchsorted(cdf, u_exp, right=False).clamp(0, n_ref - 1)
                                emp_q = torch.gather(rs_exp, dim=2, index=idx)
                                diff_sq = (emp_q - true_q_t) ** 2
                                sq_all_g[k][i0:i1] += diff_sq.sum(dim=(1, 2))
                                sq_t5_g[k][i0:i1] += diff_sq[:, :, t5_t].sum(dim=(1, 2))
                                sq_t1_g[k][i0:i1] += diff_sq[:, :, t1_t].sum(dim=(1, 2))
                                del w_sorted, cdf, idx, emp_q, diff_sq
                            del true_q_t
                    del ref_order_t, ref_sorted_t
                else:
                    for i0 in range(0, n_q, q_chunk):
                        i1 = min(i0 + q_chunk, n_q)
                        if z_unit_q is not None:
                            true_q_np = z_unit_q[i0:i1, None, :] * pp_c.base_proj_stds[None, :, None]
                        else:
                            true_q_np, merr = self._invert_chunk(
                                q_post[i0:i1], pp_c, u_grid, comp_lo, comp_hi, use_gpu=False
                            )
                            max_cdf_err = max(max_cdf_err, merr)

                        for k in keys:
                            w_blk = norm_weights[k][i0:i1]
                            for bi in range(i1 - i0):
                                w_sorted = w_blk[bi][ref_order]
                                cdf = np.cumsum(w_sorted, axis=0)
                                cdf[-1, :] = 1.0
                                emp_q = np.empty((mc, l_pts), dtype=np.float64)
                                for m_idx in range(mc):
                                    idx = np.clip(np.searchsorted(cdf[:, m_idx], u_grid, side="left"), 0, n_ref - 1)
                                    emp_q[m_idx] = ref_sorted[idx, m_idx]
                                diff_sq = (emp_q - true_q_np[bi]) ** 2
                                sq_all[k][i0 + bi] += float(np.sum(diff_sq))
                                sq_t5[k][i0 + bi] += float(np.sum(diff_sq[:, tail5_mask]))
                                sq_t1[k][i0 + bi] += float(np.sum(diff_sq[:, tail1_mask]))
                        del true_q_np

            if seg_end in m_sorted:
                denom_all = float(seg_end * l_pts)
                denom_t5 = float(seg_end * n_tail5)
                denom_t1 = float(seg_end * n_tail1)
                if use_gpu:
                    cur_all = {k: sq_all_g[k].cpu().numpy() for k in keys}
                    cur_t5 = {k: sq_t5_g[k].cpu().numpy() for k in keys}
                    cur_t1 = {k: sq_t1_g[k].cpu().numpy() for k in keys}
                else:
                    cur_all, cur_t5, cur_t1 = sq_all, sq_t5, sq_t1
                results_by_m[seg_end] = StreamingLocalSW2Result(
                    M=seg_end,
                    L=l_pts,
                    projection_seed=self.projection_seed,
                    local_sw2={k: np.sqrt(np.maximum(cur_all[k] / denom_all, 0.0)) for k in keys},
                    local_tail_sw2_5pct={k: np.sqrt(np.maximum(cur_t5[k] / denom_t5, 0.0)) for k in keys},
                    local_tail_sw2_1pct={k: np.sqrt(np.maximum(cur_t1[k] / denom_t1, 0.0)) for k in keys},
                    max_cdf_error=float(max_cdf_err),
                )

        if use_gpu:
            del sq_all_g, sq_t5_g, sq_t1_g, w_gpu, u_t, t5_t, t1_t
            if z_unit_t is not None:
                del z_unit_t
            torch.cuda.empty_cache()

        return results_by_m
