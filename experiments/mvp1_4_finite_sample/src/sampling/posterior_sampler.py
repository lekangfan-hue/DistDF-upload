"""Exact float64 posterior mixture sampler P(Y | X) = sum_k q_k(X) P(Y | z=k).

Matches experiments/mvp1_1/src/data_generators.py::BaseScenarioGenerator.sample_component
bit-for-bit in distribution:
  - Gaussian component (nu is None):      Y = mu_k + L_k Z, Z ~ N(0, I_{D_Y})
  - Standardized Student-t (nu > 2):      Y = mu_k + sqrt((nu - 2) / chi2_nu) * L_k Z
    so exact Cov(Y | z=k) == L_k L_k^T == component_covs[k].
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch


class PosteriorMixtureSampler:
    """Fast GPU/CPU float64 exact sampler from analytic posterior mixtures P(Y | X_i)."""

    def __init__(self, generator, device: Optional[torch.device] = None):
        self.generator = generator
        self.n_states = int(generator.n_states)
        self.d_y = int(generator.D_Y)
        self.device = device if device is not None else torch.device("cpu")

        self.means_t = torch.as_tensor(
            np.asarray(generator.component_means, dtype=np.float64), dtype=torch.float64, device=self.device
        )  # (K, D_Y)
        self.chols_t = torch.as_tensor(
            np.asarray(generator.component_chols, dtype=np.float64), dtype=torch.float64, device=self.device
        )  # (K, D_Y, D_Y)
        self.nus = [None if v is None else float(v) for v in generator.component_nus]
        for k, nu in enumerate(self.nus):
            if nu is not None and nu <= 2.0:
                raise ValueError(f"Component {k} has Student-t nu={nu} <= 2.0")

    def sample_batch_torch(
        self,
        q_nk: np.ndarray,
        n_samples: int,
        seed: int,
    ) -> torch.Tensor:
        """Draw n_samples i.i.d. future trajectories per context in strict float64.

        Args:
            q_nk: (N, K) float64 posterior mixture probabilities (each row sums to 1).
            n_samples: number of i.i.d. trajectories per context.
            seed: deterministic integer seed.

        Returns:
            Tensor of shape (N, n_samples, D_Y) in float64 on self.device.
        """
        q64 = np.asarray(q_nk, dtype=np.float64)
        if q64.ndim == 1:
            q64 = q64[None, :]
        n_ctx, k_states = q64.shape
        if k_states != self.n_states:
            raise ValueError(f"Expected K={self.n_states}, got {k_states}")
        # Normalize rows safely
        q64 = np.clip(q64, 0.0, 1.0)
        q64 = q64 / np.sum(q64, axis=1, keepdims=True)

        rng_np = np.random.default_rng(int(seed))
        # Draw categorical state indices z ~ Categorical(q_i) for shape (N, n_samples)
        cdf = np.cumsum(q64, axis=1)
        cdf[:, -1] = 1.0
        u = rng_np.random((n_ctx, int(n_samples)))
        # Vectorized per-row inverse CDF lookup
        z_idx = (u[:, :, None] > cdf[:, None, :]).sum(axis=2).astype(np.int64)
        z_idx = np.clip(z_idx, 0, self.n_states - 1)

        # Draw standard normal innovations on target device in strict float64
        gen_t = torch.Generator(device=self.device)
        gen_t.manual_seed(int(seed) + 104729)
        z_std = torch.randn((n_ctx, int(n_samples), self.d_y), dtype=torch.float64, device=self.device, generator=gen_t)

        flat_z = z_idx.reshape(-1)
        flat_std = z_std.reshape(-1, self.d_y)
        out = torch.empty_like(flat_std)

        for k in range(self.n_states):
            mask_np = flat_z == k
            cnt = int(np.sum(mask_np))
            if cnt == 0:
                continue
            mask_t = torch.as_tensor(mask_np, dtype=torch.bool, device=self.device)
            y_k = flat_std[mask_t] @ self.chols_t[k].T
            nu_k = self.nus[k]
            if nu_k is not None:
                chi2_np = rng_np.chisquare(nu_k, size=(cnt, 1))
                scale_np = np.sqrt((nu_k - 2.0) / np.maximum(chi2_np, 1e-15))
                scale_t = torch.as_tensor(scale_np, dtype=torch.float64, device=self.device)
                y_k = y_k * scale_t
            out[mask_t] = y_k + self.means_t[k].unsqueeze(0)

        return out.reshape(n_ctx, int(n_samples), self.d_y)

    def sample_batch_numpy(
        self,
        q_nk: np.ndarray,
        n_samples: int,
        seed: int,
    ) -> np.ndarray:
        """Convenience wrapper returning a float64 NumPy array of shape (N, n_samples, D_Y)."""
        return self.sample_batch_torch(q_nk, n_samples, seed).detach().cpu().numpy()
