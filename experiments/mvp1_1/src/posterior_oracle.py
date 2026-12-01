"""Strict Posterior Oracle P(Y | X) = sum_k P(z=k | X) P(Y | z=k).

CRITICAL BOUNDARY:
    This module is used ONLY for evaluation, diagnostics, and Method 6 (Posterior Oracle
    Metric). Latent states z, true generative parameters, and posterior probabilities
    must NEVER be exposed to MSE-Metric or ES-Metric.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm, t as student_t
import torch

from src.oracle_distribution import sample_unit_projections
from experiments.mvp1_1.src.data_generators import BaseScenarioGenerator


class PosteriorOracle:
    """Exact Bayes posterior P(z | X) and posterior predictive distribution P(Y | X)."""

    def __init__(self, generator: BaseScenarioGenerator):
        self.generator = generator
        self.history_model = generator.history_model
        self.n_states = generator.n_states
        self.H = generator.H
        self.C_Y = generator.C_Y
        self.D_Y = generator.D_Y
        self._proj_cache: Dict[Tuple[int, int], np.ndarray] = {}

    def _get_projections(self, num_projections: int, projection_seed: int) -> np.ndarray:
        key = (int(num_projections), int(projection_seed))
        if key not in self._proj_cache:
            rng = np.random.default_rng(int(projection_seed))
            self._proj_cache[key] = sample_unit_projections(int(num_projections), self.D_Y, rng)
        return self._proj_cache[key]

    def posterior_prob(self, X: np.ndarray) -> np.ndarray:
        """Compute exact posterior state probabilities q_k(X) = P(z=k | X), shape (N, K)."""
        return self.history_model.posterior_prob(X)

    def posterior_mean(self, X: np.ndarray) -> np.ndarray:
        """Exact posterior predictive mean mu(X) = sum_k q_k(X) mu_k, shape (N, H, C_Y)."""
        q = self.posterior_prob(X)  # (N, K)
        mu_flat = q @ self.generator.component_means  # (N, D_Y)
        return mu_flat.reshape(q.shape[0], self.H, self.C_Y)

    def posterior_covariance(self, X: np.ndarray) -> np.ndarray:
        """Exact law-of-total-covariance Sigma(X) = sum_k q_k(Sigma_k + mu_k mu_k^T) - mu(X) mu(X)^T.

        Returns shape (N, D_Y, D_Y) in float64.
        """
        q = self.posterior_prob(X)  # (N, K)
        means = self.generator.component_means  # (K, D_Y)
        covs = self.generator.component_covs    # (K, D_Y, D_Y)
        second_moments = covs + np.einsum("ki,kj->kij", means, means)  # (K, D_Y, D_Y)
        mix_second = np.einsum("nk,kij->nij", q, second_moments)       # (N, D_Y, D_Y)
        mu = q @ means  # (N, D_Y)
        cov = mix_second - np.einsum("ni,nj->nij", mu, mu)
        # Symmetrize for numerical hygiene
        return 0.5 * (cov + np.swapaxes(cov, 1, 2))

    def posterior_predictive_samples(
        self,
        X: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw exact samples from mixture P(Y | X) = sum_k q_k(X) P(Y | z=k).

        Returns shape (N, n_samples, H, C_Y) float32.
        """
        q = self.posterior_prob(X)  # (N, K)
        n_queries = q.shape[0]
        s = int(n_samples)
        cdf = np.cumsum(q, axis=1)
        cdf[:, -1] = 1.0

        # Inverse-transform sampling of component indices (N, S)
        u = rng.random((n_queries, s))
        comp_idx = (u[:, :, None] > cdf[:, None, :]).sum(axis=2)
        comp_idx = np.clip(comp_idx, 0, self.n_states - 1)

        out = np.empty((n_queries * s, self.D_Y), dtype=np.float64)
        flat_comp = comp_idx.reshape(-1)
        for k in range(self.n_states):
            mask = flat_comp == k
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            out[mask] = self.generator.sample_component(k, cnt, rng)

        return out.reshape(n_queries, s, self.H, self.C_Y).astype(np.float32)

    def _mixture_marginal_cdf(
        self,
        y: np.ndarray,
        q: np.ndarray,
        means_k: np.ndarray,
        vars_k: np.ndarray,
        nus_k: Sequence[Optional[float]],
    ) -> np.ndarray:
        """Evaluate exact marginal mixture CDF F(y | X) = sum_k q_k(X) F_k(y).

        Args:
            y: shape (N, M_coords)
            q: shape (N, K)
            means_k: shape (K, M_coords)
            vars_k: shape (K, M_coords)
        """
        cdf_total = np.zeros_like(y, dtype=np.float64)
        for k in range(self.n_states):
            std_k = np.sqrt(np.maximum(vars_k[k][None, :], 1e-12))
            z_val = (y - means_k[k][None, :]) / std_k
            nu = nus_k[k]
            if nu is None:
                fk = norm.cdf(z_val)
            else:
                # Recall Y_coord = sqrt((nu - 2) / nu) * std_k * T_nu  =>  T_nu = z_val / sqrt((nu-2)/nu)
                scale_factor = np.sqrt((float(nu) - 2.0) / float(nu))
                fk = student_t.cdf(z_val / scale_factor, df=float(nu))
            cdf_total += q[:, k : k + 1] * fk
        return cdf_total

    def posterior_quantiles(
        self,
        X: np.ndarray,
        probs: Sequence[float] = (0.01, 0.05, 0.95, 0.99),
        n_bisect: int = 44,
    ) -> np.ndarray:
        """Exact analytical marginal quantiles of P(Y_{h,c} | X) via vectorized bisection.

        Avoids Monte Carlo approximation error at extreme tails (0.01 / 0.99).
        Returns shape (N, len(probs), H, C_Y) in float64.
        """
        q = self.posterior_prob(X)  # (N, K)
        n_queries = q.shape[0]
        means_k, vars_k, nus_k = self.generator.component_marginal_params()  # (K, D_Y)

        # Optimization: if all D_Y coordinates share identical marginal params (Scenarios B, C, D),
        # solve once per query and broadcast across D_Y!
        all_coords_identical = (
            np.allclose(means_k, means_k[:, :1]) and np.allclose(vars_k, vars_k[:, :1])
        )
        if all_coords_identical:
            m_use = means_k[:, :1]
            v_use = vars_k[:, :1]
        else:
            m_use = means_k
            v_use = vars_k

        m_coords = m_use.shape[1]
        out = np.empty((n_queries, len(probs), m_coords), dtype=np.float64)

        # Conservative bracket guaranteed to contain 0.001..0.999 quantiles even for nu=3
        max_abs_mu = float(np.max(np.abs(m_use)))
        max_std = float(np.max(np.sqrt(v_use)))
        bound = max_abs_mu + 40.0 * max_std

        for pi, p_target in enumerate(probs):
            lo = np.full((n_queries, m_coords), -bound, dtype=np.float64)
            hi = np.full((n_queries, m_coords), bound, dtype=np.float64)
            for _ in range(n_bisect):
                mid = 0.5 * (lo + hi)
                f_mid = self._mixture_marginal_cdf(mid, q, m_use, v_use, nus_k)
                too_low = f_mid < float(p_target)
                lo = np.where(too_low, mid, lo)
                hi = np.where(too_low, hi, mid)
            out[:, pi, :] = 0.5 * (lo + hi)

        if all_coords_identical:
            out = np.broadcast_to(out, (n_queries, len(probs), self.D_Y)).copy()
        return out.reshape(n_queries, len(probs), self.H, self.C_Y)

    def sorted_projected_samples(
        self,
        X: np.ndarray,
        num_projections: int,
        num_samples: int,
        projection_seed: int,
        sample_seed: int,
    ) -> np.ndarray:
        """Draw P(Y | X) samples, project onto fixed unit directions, and sort along sample axis.

        Returns shape (N, M, S) float32.
        """
        rng = np.random.default_rng(int(sample_seed))
        samples = self.posterior_predictive_samples(X, n_samples=num_samples, rng=rng)  # (N, S, H, C)
        flat = samples.reshape(samples.shape[0], num_samples, self.D_Y).astype(np.float64)
        proj = self._get_projections(num_projections, projection_seed)  # (M, D_Y)
        # (N, S, D_Y) @ (D_Y, M) -> (N, S, M) -> transpose -> (N, M, S)
        projected = np.einsum("nsd,md->nms", flat, proj)
        projected.sort(axis=2)
        return projected.astype(np.float32)

    def posterior_sliced_wasserstein(
        self,
        X1: np.ndarray,
        X2: np.ndarray,
        num_projections: int = 16,
        num_samples: int = 128,
        projection_seed: int = 20261201,
        sample_seed_1: int = 1001,
        sample_seed_2: int = 1002,
        device: Optional[torch.device] = None,
        batch_size: int = 256,
    ) -> np.ndarray:
        """Compute pairwise MC-SW2 matrix between P(Y | X1_i) and P(Y | X2_j), shape (N1, N2).

        Uses the exact identity for equal-size sorted 1D empirical distributions:
            MC-SW2^2(P_i, Q_j) = (1 / (M * S)) * ||U_i - V_j||_F^2
        where U_i, V_j are the sorted projection matrices of shape (M, S).
        """
        u = self.sorted_projected_samples(
            X1, num_projections, num_samples, projection_seed, sample_seed_1
        )  # (N1, M, S)
        if X1 is X2 and sample_seed_1 == sample_seed_2:
            v = u
        else:
            v = self.sorted_projected_samples(
                X2, num_projections, num_samples, projection_seed, sample_seed_2
            )  # (N2, M, S)

        return pairwise_mc_sw2_from_sorted(u, v, device=device, batch_size=batch_size)


def pairwise_mc_sw2_from_sorted(
    u_sorted: np.ndarray,
    v_sorted: np.ndarray,
    device: Optional[torch.device] = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute pairwise MC-SW2 matrix (N1, N2) from sorted projected sample arrays (N, M, S)."""
    n1, m, s = u_sorted.shape
    n2 = v_sorted.shape[0]
    denom = float(m * s)

    u_flat = u_sorted.reshape(n1, m * s)
    v_flat = v_sorted.reshape(n2, m * s)

    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        v_t = torch.tensor(v_flat, dtype=torch.float32, device=device)
        v_sq = torch.sum(v_t ** 2, dim=1)  # (N2,)
        out = np.empty((n1, n2), dtype=np.float64)
        with torch.no_grad():
            for start in range(0, n1, batch_size):
                end = min(start + batch_size, n1)
                u_t = torch.tensor(u_flat[start:end], dtype=torch.float32, device=device)
                u_sq = torch.sum(u_t ** 2, dim=1)
                sq = torch.clamp(u_sq[:, None] + v_sq[None, :] - 2.0 * (u_t @ v_t.T), min=0.0) / denom
                out[start:end] = torch.sqrt(sq).cpu().numpy().astype(np.float64)
        return out

    u64 = u_flat.astype(np.float64)
    v64 = v_flat.astype(np.float64)
    u_sq = np.sum(u64 ** 2, axis=1)
    v_sq = np.sum(v64 ** 2, axis=1)
    sq = np.maximum(u_sq[:, None] + v_sq[None, :] - 2.0 * (u64 @ v64.T), 0.0) / denom
    return np.sqrt(sq)
