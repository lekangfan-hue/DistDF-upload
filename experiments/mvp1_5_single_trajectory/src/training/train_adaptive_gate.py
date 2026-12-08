"""Train-time gates and the predeclared shuffled intervention."""
import numpy as np
import torch

from ..distribution.adaptive_fusion import bounded_weights
from ..utils.reproducibility import rng_for


def context_weights(model, features: torch.Tensor, minimum: float) -> torch.Tensor:
    if model.gate is None:
        raise ValueError("An adaptive model must have a gate")
    return bounded_weights(model.gate(features).squeeze(-1), minimum)


def shuffled_weights(weights: torch.Tensor, seed: int) -> tuple[torch.Tensor, np.ndarray]:
    permutation = rng_for(seed, 5020).permutation(len(weights))
    if np.array_equal(permutation, np.arange(len(weights))):
        permutation = np.roll(permutation, 1)
    return weights.detach()[permutation], permutation
