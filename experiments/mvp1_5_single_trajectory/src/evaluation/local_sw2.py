"""Shared sliced projections and empirical quantiles of weighted reference futures."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SortedReference:
    values: torch.Tensor
    order: torch.Tensor

    @classmethod
    def from_values(cls, values: torch.Tensor):
        ordered = torch.sort(values.T.contiguous(), dim=-1, stable=True)
        return cls(ordered.values, ordered.indices)

    def cumulative(self, weights):
        masses = weights[:, self.order]
        cdf = masses.cumsum(-1).clamp_max(1)
        cdf[..., -1] = 1.0
        return masses, cdf

    def quantiles_from_cdf(self, cdf, levels):
        levels = levels.expand(cdf.shape[0], cdf.shape[1], -1).contiguous()
        index = torch.searchsorted(cdf.contiguous(), levels, right=False).clamp_max(self.values.shape[-1] - 1)
        return self.values.unsqueeze(0).expand(cdf.shape[0], -1, -1).gather(2, index)


class SlicedDistance:
    def __init__(self, future, directions, levels, block_size):
        self.blocks = [
            SortedReference.from_values(future @ projection.T.contiguous())
            for projection in directions.split(block_size)
        ]
        self.levels = levels

    def __call__(self, weights, truth):
        total = torch.zeros(len(weights), dtype=weights.dtype, device=weights.device)
        start = 0
        for block in self.blocks:
            _, cdf = block.cumulative(weights)
            empirical = block.quantiles_from_cdf(cdf, self.levels)
            count = block.values.shape[0]
            total += (empirical - truth[:, start:start + count]).square().sum(dim=(1, 2))
            start += count
        return (total / (start * self.levels.numel())).sqrt()
