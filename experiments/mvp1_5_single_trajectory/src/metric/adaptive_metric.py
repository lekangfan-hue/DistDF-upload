"""History-only gate features and independent metric and gate modules."""
import numpy as np
from scipy.special import xlogy
from torch import nn

from .history_encoder import HistoryEncoder


def gate_features(history: np.ndarray) -> np.ndarray:
    x = np.asarray(history, dtype=np.float64)
    centered = x - x.mean(axis=1, keepdims=True)
    variance = np.mean(centered ** 2, axis=1)
    unit = centered / np.sqrt(np.maximum(variance, 1e-8))[:, None, :]
    lag_corr = [
        np.mean(unit[:, lag:] * unit[:, :-lag], axis=1) for lag in (1, 2, 4, 8)
    ]
    i, j = np.triu_indices(x.shape[2], k=1)
    cross = np.mean(unit[:, :, i] * unit[:, :, j], axis=1)
    blocks = np.stack(np.array_split(x, 4, axis=1), axis=1)
    rolling = np.std(np.log1p(np.var(blocks, axis=2)), axis=1)
    power = np.abs(np.fft.rfft(centered, axis=1)[:, 1:]) ** 2
    probability = power / np.maximum(power.sum(axis=1, keepdims=True), 1e-8)
    entropy = -xlogy(probability, probability).sum(axis=1) / np.log(power.shape[1])
    lower, upper = np.quantile(x, [0.05, 0.95], axis=1)
    capped = np.clip(x, lower[:, None, :], upper[:, None, :])
    capped -= capped.mean(axis=1, keepdims=True)
    kurtosis = (capped ** 4).mean(axis=1) / np.maximum((capped ** 2).mean(axis=1) ** 2, 1e-8)
    rate = np.abs(np.diff(x, axis=1)).mean(axis=1)
    return np.concatenate([
        x.mean(axis=1), np.log1p(variance), *lag_corr, cross, rolling, entropy, kurtosis, rate,
    ], axis=1)


class AdaptiveMetric(nn.Module):
    def __init__(self, input_dim: int, gate_dim: int, config: dict, adaptive: bool) -> None:
        super().__init__()
        self.encoder = HistoryEncoder(input_dim, config["hidden"], config["embedding"])
        self.gate = None
        if adaptive:
            hidden = config["gate_hidden"]
            self.gate = nn.Sequential(nn.Linear(gate_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
