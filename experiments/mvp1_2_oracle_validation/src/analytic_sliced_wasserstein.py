"""Analytic Sliced-Wasserstein-2 via Quantile Embedding and exact local empirical comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from experiments.mvp1_1.src.data_generators import BaseScenarioGenerator
from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    AnalyticPosteriorModel,
    ProjectedScenarioParams,
    build_projected_scenario_params,
    generate_nested_projections,
)
from experiments.mvp1_2_oracle_validation.src.posterior_quantile import (
    QuantileInversionResult,
    invert_projected_mixture_quantiles,
)


def make_quantile_grid(n_quantiles: int) -> np.ndarray:
    """Midpoint uniform quantile grid u_l = (l + 0.5) / L in float64."""
    l_pts = int(n_quantiles)
    return (np.arange(l_pts, dtype=np.float64) + 0.5) / float(l_pts)


@dataclass
class EmbeddingRecord:
    """Cached Quantile Embedding Psi(X) = Flatten(Q_{v_m}(u_l | X)) / sqrt(M * L)."""

    quantiles_nml: np.ndarray     # (N, M, L), float64
    embedding: np.ndarray         # (N, M * L), float64
    max_cdf_error: float
    mean_cdf_error: float
    iterations_used: int
    M: int
    L: int


def pairwise_sw2_from_embeddings(
    psi_a: np.ndarray,
    psi_b: np.ndarray,
    chunk_size: int = 256,
) -> np.ndarray:
    """Compute exact Euclidean distance ||Psi(X_i) - Psi(X_j)||_2 in float64 with chunking.

    Note:
        Because Psi(X) = Flatten(Q_{v_m}(u_l | X)) / sqrt(M * L),
        ||Psi(X_i) - Psi(X_j)||_2 == Analytic-SW2(P(Y | X_i), P(Y | X_j)) identically.
    """
    a = np.asarray(psi_a, dtype=np.float64)
    b = np.asarray(psi_b, dtype=np.float64)
    n_a = a.shape[0]
    n_b = b.shape[0]
    b_sq = np.sum(b ** 2, axis=1)  # (N_b,)

    out = np.empty((n_a, n_b), dtype=np.float64)
    for start in range(0, n_a, int(chunk_size)):
        end = min(start + int(chunk_size), n_a)
        ac = a[start:end]
        a_sq = np.sum(ac ** 2, axis=1)
        sq = np.maximum(a_sq[:, None] + b_sq[None, :] - 2.0 * (ac @ b.T), 0.0)
        out[start:end] = np.sqrt(sq)

    if psi_a is psi_b:
        np.fill_diagonal(out, 0.0)
    return out


class AnalyticSlicedWassersteinOracle:
    """Caching analytic Posterior Oracle using exact projected CDFs and quantile embeddings."""

    def __init__(
        self,
        generator: BaseScenarioGenerator,
        max_projections: int = 256,
        projection_seed: int = 20261201,
        bisection_iterations: int = 40,
        cdf_tolerance: float = 1e-7,
        chunk_size: int = 64,
    ):
        self.generator = generator
        self.posterior_model = AnalyticPosteriorModel(generator.history_model)
        self.max_projections = int(max_projections)
        self.projection_seed = int(projection_seed)
        self.bisection_iterations = int(bisection_iterations)
        self.cdf_tolerance = float(cdf_tolerance)
        self.chunk_size = int(chunk_size)

        self.nested_projections = generate_nested_projections(
            max_projections=self.max_projections,
            dim=generator.D_Y,
            seed=self.projection_seed,
        )
        self._proj_params_cache: Dict[int, ProjectedScenarioParams] = {}
        self._post_cache: Dict[str, np.ndarray] = {}
        self._emb_cache: Dict[Tuple[str, int, int], EmbeddingRecord] = {}

    def get_projections(self, M: int) -> np.ndarray:
        m = int(M)
        if m > self.max_projections:
            raise ValueError(f"Requested M={m} > max_projections={self.max_projections}")
        return self.nested_projections[:m]

    def get_projected_params(self, M: int) -> ProjectedScenarioParams:
        m = int(M)
        if m not in self._proj_params_cache:
            self._proj_params_cache[m] = build_projected_scenario_params(
                self.generator, self.get_projections(m)
            )
        return self._proj_params_cache[m]

    def posterior_prob(self, X: np.ndarray, cache_key: Optional[str] = None) -> np.ndarray:
        if cache_key is not None and cache_key in self._post_cache:
            return self._post_cache[cache_key]
        q = self.posterior_model.posterior_prob(X)
        if cache_key is not None:
            self._post_cache[cache_key] = q
        return q

    def quantile_embedding(
        self,
        X: np.ndarray,
        M: int,
        L: int,
        cache_key: Optional[str] = None,
        use_scale_factorization: bool = True,
    ) -> EmbeddingRecord:
        """Compute (or retrieve cached) float64 Quantile Embedding Psi(X)."""
        m, l_pts = int(M), int(L)
        if cache_key is not None and (cache_key, m, l_pts) in self._emb_cache:
            return self._emb_cache[(cache_key, m, l_pts)]

        q = self.posterior_prob(X, cache_key=cache_key)
        pp = self.get_projected_params(m)
        u_grid = make_quantile_grid(l_pts)
        inv: QuantileInversionResult = invert_projected_mixture_quantiles(
            posterior_weights=q,
            proj_params=pp,
            u_grid=u_grid,
            n_iterations=self.bisection_iterations,
            cdf_tolerance=self.cdf_tolerance,
            use_scale_factorization=use_scale_factorization,
            chunk_size=self.chunk_size,
        )
        scale = 1.0 / np.sqrt(float(m * l_pts))
        emb = inv.quantiles.reshape(q.shape[0], m * l_pts) * scale
        rec = EmbeddingRecord(
            quantiles_nml=inv.quantiles,
            embedding=emb,
            max_cdf_error=inv.max_cdf_error,
            mean_cdf_error=inv.mean_cdf_error,
            iterations_used=inv.iterations_used,
            M=m,
            L=l_pts,
        )
        if cache_key is not None:
            self._emb_cache[(cache_key, m, l_pts)] = rec
        return rec

    def distance_matrix(
        self,
        X1: np.ndarray,
        X2: np.ndarray,
        M: int,
        L: int,
        key1: Optional[str] = None,
        key2: Optional[str] = None,
    ) -> np.ndarray:
        """Exact Analytic-SW2(P(Y | X1_i), P(Y | X2_j)) matrix of shape (N1, N2) in float64."""
        rec1 = self.quantile_embedding(X1, M=M, L=L, cache_key=key1)
        if X1 is X2 and key1 == key2:
            rec2 = rec1
        else:
            rec2 = self.quantile_embedding(X2, M=M, L=L, cache_key=key2)
        return pairwise_sw2_from_embeddings(rec1.embedding, rec2.embedding)


def compute_local_distribution_analytic_sw2(
    weights: np.ndarray,
    ref_futures: np.ndarray,
    true_quantiles_nml: np.ndarray,
    projections: np.ndarray,
    u_grid: np.ndarray,
    device: Optional[torch.device] = None,
    batch_size: int = 64,
) -> np.ndarray:
    """Compute Analytic-SW2(P_hat_theta(Y | X_i), P(Y | X_i)) with ZERO Monte Carlo Oracle noise.

    Compares weighted empirical projected quantiles of P_hat_theta = sum_j w_{ij} delta_{Y_j}
    against exact analytical posterior quantiles Q_{v_m}(u_l | X_i) on the identical (M, L) grid.
    """
    n_q, n_ref = weights.shape
    m_proj = projections.shape[0]
    l_pts = len(u_grid)
    assert true_quantiles_nml.shape == (n_q, m_proj, l_pts)

    rf_flat = ref_futures.reshape(n_ref, -1).astype(np.float64)
    proj_t = np.asarray(projections, dtype=np.float64).T  # (D_Y, M)

    # Sort reference projections ONCE in float64
    ref_proj = rf_flat @ proj_t  # (N_ref, M)
    ref_order = np.argsort(ref_proj, axis=0, kind="mergesort")
    ref_sorted = np.take_along_axis(ref_proj, ref_order, axis=0)  # (N_ref, M)

    use_gpu = device is not None and device.type == "cuda" and torch.cuda.is_available()
    sw2_sq = np.empty(n_q, dtype=np.float64)

    if use_gpu:
        # Use float64 on GPU to guarantee exact CPU/GPU numerical equivalence
        ref_order_t = torch.tensor(ref_order, dtype=torch.long, device=device)
        ref_sorted_t = torch.tensor(ref_sorted.T, dtype=torch.float64, device=device)  # (M, N_ref)
        u_t = torch.tensor(u_grid, dtype=torch.float64, device=device)
        with torch.no_grad():
            for start in range(0, n_q, int(batch_size)):
                end = min(start + int(batch_size), n_q)
                bsz = end - start
                w_b = torch.tensor(weights[start:end], dtype=torch.float64, device=device)
                w_b = w_b / torch.clamp(w_b.sum(dim=1, keepdim=True), min=1e-15)
                w_sorted = w_b[:, ref_order_t].permute(0, 2, 1).contiguous()  # (B, M, N_ref)
                cdf = torch.cumsum(w_sorted, dim=2)
                cdf[:, :, -1] = 1.0
                u_exp = u_t.view(1, 1, l_pts).expand(bsz, m_proj, l_pts).contiguous()
                idx = torch.searchsorted(cdf, u_exp, right=False).clamp(0, n_ref - 1)
                emp_q = torch.gather(
                    ref_sorted_t.unsqueeze(0).expand(bsz, m_proj, n_ref), dim=2, index=idx
                )
                true_q = torch.tensor(true_quantiles_nml[start:end], dtype=torch.float64, device=device)
                sw2_sq[start:end] = torch.mean((emp_q - true_q) ** 2, dim=(1, 2)).cpu().numpy()
    else:
        for i in range(n_q):
            w_i = np.asarray(weights[i], dtype=np.float64)
            w_i = w_i / max(float(np.sum(w_i)), 1e-15)
            w_sorted = w_i[ref_order]  # (N_ref, M)
            cdf = np.cumsum(w_sorted, axis=0)
            cdf[-1, :] = 1.0
            emp_q = np.empty((m_proj, l_pts), dtype=np.float64)
            for m in range(m_proj):
                idx = np.clip(np.searchsorted(cdf[:, m], u_grid, side="left"), 0, n_ref - 1)
                emp_q[m] = ref_sorted[idx, m]
            sw2_sq[i] = float(np.mean((emp_q - true_quantiles_nml[i]) ** 2))

    return np.sqrt(np.maximum(sw2_sq, 0.0))
