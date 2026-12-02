"""Exact float64 Cholesky posterior inference reusing MVP-1.2 validated implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from experiments.mvp1_2_oracle_validation.src.posterior_cdf import (
    AnalyticPosteriorModel,
)


@dataclass
class PosteriorDistribution:
    """Exact posterior mixture distribution P(Y | X) = sum_k q_k(X) P(Y | z=k)."""

    weights: np.ndarray        # (N, K) or (K,) float64 posterior probabilities
    scenario_name: str
    generator: object          # BaseScenarioGenerator instance


__all__ = ["AnalyticPosteriorModel", "PosteriorDistribution"]
