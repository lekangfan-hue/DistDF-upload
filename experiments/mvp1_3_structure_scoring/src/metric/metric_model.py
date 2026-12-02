"""Unified metric learning architecture for M2-M7 (and auxiliary Mean-only-Control).

Architecture:
    h_i = f_phi(X_i) in R^{embedding_dim}
    d_theta(X_i, X_j) = ||A_theta (h_i - h_j)||_2^2

All Oracle-supervised methods (M2 ES, M3 VS, M4 TW, M5 ES+VS, M6 ES+TW, M7 FCDM, and
auxiliary Mean-only-Control) share the exact same encoder class, parameter count,
optimizer, pair/triplet sampler, and training budget.

Historical baselines M0 (Euclidean) and M1 (MSE-Metric) strictly preserve MVP-1.1/1.2.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


class UnifiedMetricNet(nn.Module):
    """Shared lightweight contextual metric encoder: d_theta(X_i, X_j) = ||A_theta (h_i - h_j)||_2^2."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        embedding_dim: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.embedding_dim = int(embedding_dim)

        layers = [
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        layers.append(nn.Linear(self.hidden_dim, self.embedding_dim))
        self.encoder = nn.Sequential(*layers)

        # Metric linear projection A_theta (initialized near identity for stable early gradients)
        self.metric_proj = nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
        nn.init.eye_(self.metric_proj.weight)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return latent context embedding h_i = f_phi(X_i) of shape (B, embedding_dim)."""
        return self.encoder(x)

    def projected_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return A_theta h_i so ||A_theta (h_i - h_j)||_2^2 = ||z_i - z_j||_2^2."""
        return self.metric_proj(self.encoder(x))

    def pair_squared_distance(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        """Compute d_theta(X_i, X_j) = ||A_theta (h_i - h_j)||_2^2 of shape (B,)."""
        diff = self.projected_embedding(x_i) - self.projected_embedding(x_j)
        return torch.sum(diff * diff, dim=-1)

    @torch.no_grad()
    def pairwise_distance_matrix(
        self,
        x_query: np.ndarray,
        x_ref: np.ndarray,
        device: torch.device,
        return_sqrt: bool = False,
    ) -> np.ndarray:
        """Compute exact (N_q, N_r) distance matrix in float64."""
        self.eval()
        zq = self.projected_embedding(torch.as_tensor(x_query, dtype=torch.float32, device=device)).double()
        zr = self.projected_embedding(torch.as_tensor(x_ref, dtype=torch.float32, device=device)).double()
        qn = torch.sum(zq * zq, dim=1)
        rn = torch.sum(zr * zr, dim=1)
        d_sq = torch.clamp(qn[:, None] + rn[None, :] - 2.0 * (zq @ zr.T), min=0.0)
        out = torch.sqrt(d_sq) if return_sqrt else d_sq
        return out.cpu().numpy()


def bundle_to_feature_matrix(bundle, use_stft: bool = True) -> np.ndarray:
    """Concatenate Reference-standardized time (and optional STFT) features into (N, D_in) float32."""
    if use_stft:
        return np.concatenate([bundle.time_features, bundle.freq_features], axis=1).astype(np.float32)
    return np.asarray(bundle.time_features, dtype=np.float32)
