"""Whole-trajectory and observed reference-bank resampling."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch

from experiments.mvp1_5_single_trajectory.src.distribution.ess_controller import matched_weights
from experiments.mvp1_5_single_trajectory.src.evaluation.local_sw2 import SortedReference


def empirical_quantiles(projected: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Replace the trajectory axis by inverse-ECDF quantiles."""
    n = projected.shape[-2]
    index = np.maximum(0, np.ceil(probability * n).astype(int) - 1)
    return np.take(np.sort(projected, axis=-2), index, axis=-2).swapaxes(-1, -2)


def distances(quantiles: np.ndarray, queries: int) -> np.ndarray:
    """Calculate all query–candidate SW2 distances for the shared projection grid."""
    diff = quantiles[..., :queries, None, :, :] - quantiles[..., None, queries:, :, :]
    return np.sqrt(np.mean(np.square(diff), axis=(-2, -1), dtype=np.float64))


def trajectory_draws(
    projected: np.ndarray, count: int, rng: np.random.Generator, replace: bool,
) -> np.ndarray:
    """Draw complete vectors per source, preserving each source across its comparisons."""
    contexts, size, _ = projected.shape
    if replace:
        indices = rng.integers(size, size=(count, contexts, size))
    else:
        indices = rng.random((count, contexts, size)).argsort(axis=-1)[..., : size // 2]
    return projected[np.arange(contexts)[None, :, None], indices]


def bank_counts(size: int, draws: int, folds: int, rng: np.random.Generator) -> Iterator[tuple[str, np.ndarray]]:
    """One row of context multiplicities, shared across all query and candidate predictions."""
    yield "Bootstrap", rng.multinomial(size, np.full(size, 1 / size), size=draws)
    subsamples = rng.random((draws, size)).argsort(axis=1)[:, : size // 2]
    masks = np.zeros((draws, size), dtype=np.int32)
    np.put_along_axis(masks, subsamples, 1, axis=1)
    yield "Subsampling", masks
    masks = np.zeros((folds, size), dtype=np.int32)
    for row, roster in zip(masks, np.array_split(rng.permutation(size), folds), strict=True):
        row[roster] = 1
    yield "Ensemble", masks


class ObservedBank:
    """Kernel on observed histories with one future per donor and fixed bandwidths."""

    def __init__(self, anchors: np.ndarray, bank_history: np.ndarray, projected_future: np.ndarray, ess: int):
        q = torch.from_numpy(anchors.reshape(len(anchors), -1).astype(np.float32))
        r = torch.from_numpy(bank_history.reshape(len(bank_history), -1).astype(np.float32))
        self.weights = matched_weights(torch.cdist(q, r).square(), ess).to(torch.float64)
        self.sorted_reference = SortedReference.from_values(torch.from_numpy(projected_future))
        self.size = len(r)

    def quantiles(self, counts: np.ndarray, probability: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            mass = torch.from_numpy(counts).to(torch.float64)[:, None, :] * self.weights[None]
            total = mass.sum(-1, keepdim=True)
            if torch.any(total == 0):
                raise FloatingPointError("The resampled reference kernel has zero support")
            weights = (mass / total).flatten(0, 1)
            _, cdf = self.sorted_reference.cumulative(weights)
            levels = torch.from_numpy(probability)
            quantiles = self.sorted_reference.quantiles_from_cdf(cdf, levels)
            return quantiles.reshape(*mass.shape[:2], *quantiles.shape[1:]).numpy()
