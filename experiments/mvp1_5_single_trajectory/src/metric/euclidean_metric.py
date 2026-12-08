"""Distances in the standardized history or the learned embedding."""
import torch


def squared_distance(query: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return torch.cdist(query, reference).square()


def euclidean_distance(query: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return torch.cdist(query, reference)
