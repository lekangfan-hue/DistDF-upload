"""Shared latent-conditional Oracle samples and shared random projection directions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from src.data_generators import BaseNonStationaryGenerator


@dataclass
class OracleBundle:
    """Shared Oracle future samples and projection unit vectors for fair cross-method evaluation.

    All four compared methods use the exact same `oracle_samples` and `projections`
    for each (dataset, seed) pair.
    """

    oracle_samples: np.ndarray  # shape (N_test, S, H, D), float32
    projections: np.ndarray     # shape (M, H * D), float64, unit L2 norm rows


def sample_unit_projections(num_projections: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample M isotropic unit vectors on the sphere S^{dim-1}."""
    vecs = rng.standard_normal((int(num_projections), int(dim))).astype(np.float64)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vecs / norms


def build_shared_oracle_bundle(
    generator: BaseNonStationaryGenerator,
    test_latent_params: List[Dict[str, Any]],
    num_oracle_samples: int,
    num_projections: int,
    seed: int,
) -> OracleBundle:
    """Generate shared Oracle samples from P(Y | c) and shared SW2 projections."""
    ss = np.random.SeedSequence([int(seed), 9999])
    oracle_ss, proj_ss = ss.spawn(2)
    oracle_rng = np.random.default_rng(oracle_ss)
    proj_rng = np.random.default_rng(proj_ss)

    n_test = len(test_latent_params)
    oracle_samples = np.empty(
        (n_test, int(num_oracle_samples), generator.H, generator.D),
        dtype=np.float32,
    )
    for i, c in enumerate(test_latent_params):
        oracle_samples[i] = generator.sample_oracle_futures(c, int(num_oracle_samples), oracle_rng)

    projections = sample_unit_projections(
        num_projections=num_projections,
        dim=generator.H * generator.D,
        rng=proj_rng,
    )
    return OracleBundle(oracle_samples=oracle_samples, projections=projections)
