"""Nested sampling container guaranteeing exact prefix consistency across sample sizes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import torch


@dataclass
class NestedPairSampleBatch:
    """Holds one replicate of paired maximum-size draws (Y_P^(n_max), Y_Q^(n_max)).

    For every n in sample_sizes, the subset Y_P^(n) = Y_P[:, :n, :] and Y_Q^(n) = Y_Q[:, :n, :]
    is an exact strict prefix of the n_max draw, ensuring paired comparisons across sample sizes
    and identical samples across ES, VS, QS, and TWCRPS.
    """

    y_p: torch.Tensor              # (P, n_max, D_Y) float64
    y_q: torch.Tensor              # (P, n_max, D_Y) float64
    sample_sizes: Tuple[int, ...]
    replicate_idx: int
    seed_p: int
    seed_q: int

    @property
    def n_pairs(self) -> int:
        return int(self.y_p.shape[0])

    @property
    def n_max(self) -> int:
        return int(self.y_p.shape[1])

    @property
    def d_y(self) -> int:
        return int(self.y_p.shape[2])

    def prefix(self, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if n < 1 or n > self.n_max:
            raise ValueError(f"Requested prefix n={n} out of [1, {self.n_max}]")
        return self.y_p[:, :n, :], self.y_q[:, :n, :]


def verify_nested_prefix_consistency(
    y_full: np.ndarray | torch.Tensor,
    sample_sizes: Sequence[int],
) -> bool:
    """Verify every smaller prefix is bit-for-bit identical to the leading slice of larger prefixes."""
    sizes = sorted(int(s) for s in sample_sizes)
    if isinstance(y_full, torch.Tensor):
        arr = y_full.detach().cpu().numpy()
    else:
        arr = np.asarray(y_full)
    if sizes[-1] > arr.shape[1]:
        return False
    for a, b in zip(sizes[:-1], sizes[1:]):
        sub_a = arr[:, :a, :]
        sub_b = arr[:, :b, :]
        if not np.array_equal(sub_a, sub_b[:, :a, :]):
            return False
    return True
