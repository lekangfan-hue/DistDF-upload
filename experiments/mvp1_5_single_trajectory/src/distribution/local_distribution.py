"""Reference-pool empirical distributions for cross-fold queries."""
from dataclasses import dataclass

import torch

from ..data.dataset_splitter import assert_disjoint
from .ess_controller import matched_weights


@dataclass(frozen=True)
class LocalDistribution:
    reference_futures: torch.Tensor
    weights: torch.Tensor

    @property
    def mean(self) -> torch.Tensor:
        return self.weights @ self.reference_futures


def estimate_distribution(
    distance_sq: torch.Tensor, reference_futures: torch.Tensor, target_ess: int,
    query_ids, reference_ids,
) -> LocalDistribution:
    assert_disjoint(query_ids, reference_ids)
    return LocalDistribution(reference_futures, matched_weights(distance_sq, target_ess))
