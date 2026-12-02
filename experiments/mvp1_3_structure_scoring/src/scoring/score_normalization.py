"""Train-only scale normalization and positive-weight combination of score divergences."""

from __future__ import annotations

from typing import Dict

import numpy as np


def fit_median_positive_scale(train_div_matrix: np.ndarray, eps: float = 1e-12) -> float:
    """Compute c_s = Median(D_s^{train}, D_s^{train} > 0) strictly on training pairs."""
    d = np.asarray(train_div_matrix, dtype=np.float64)
    pos = d[d > 1e-15]
    if pos.size == 0:
        return 1.0
    med = float(np.median(pos))
    return max(med, float(eps))


def normalize_divergence(div_matrix: np.ndarray, scale: float, eps: float = 1e-12) -> np.ndarray:
    """Scale divergence matrix by fitted training median c_s: D_tilde = D / (c_s + eps)."""
    return np.asarray(div_matrix, dtype=np.float64) / (float(scale) + float(eps))


def combine_normalized_divergences(
    normalized_map: Dict[str, np.ndarray],
    weights_map: Dict[str, float],
) -> np.ndarray:
    """Combine normalized score divergences with non-negative weights summing to 1."""
    total_w = float(sum(weights_map.values()))
    if total_w <= 0.0:
        raise ValueError("Combination weights must have positive sum.")
    out = None
    for name, w in weights_map.items():
        if w < 0.0:
            raise ValueError(f"Negative weight {w} for score {name} violates propriety preservation.")
        if w == 0.0:
            continue
        term = (float(w) / total_w) * np.asarray(normalized_map[name], dtype=np.float64)
        out = term if out is None else (out + term)
    assert out is not None
    return out
