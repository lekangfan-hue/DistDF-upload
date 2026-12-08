"""Energy Score for weighted empirical distributions."""
import torch


def pair_distances(query: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return torch.cdist(query, reference)


def energy_score(weights, query_to_reference, reference_to_reference):
    return (weights * query_to_reference).sum(-1) - 0.5 * ((weights @ reference_to_reference) * weights).sum(-1)
