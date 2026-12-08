"""The shared lightweight history embedding used by all learned metrics."""
import torch
from torch import nn


class HistoryEncoder(nn.Sequential):
    def __init__(self, input_dim: int, hidden: int, embedding: int) -> None:
        super().__init__(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, embedding),
        )


def time_features(history):
    return history.reshape(len(history), -1)
