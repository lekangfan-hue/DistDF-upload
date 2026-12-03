"""F0 (ES-only), F1 (Equal-3: ES+VS+TW), and F2 (Equal-4: ES+VS+QS+TW) fixed weight strategies."""

from __future__ import annotations

import numpy as np


def project_to_simplex(weights: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if np.all(w >= 0.0) and abs(float(np.sum(w)) - 1.0) < 1e-13:
        return w / np.sum(w)
    u = np.sort(w)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(w) + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.where(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    proj = np.maximum(w - theta, 0.0)
    return proj / np.sum(proj)


def f0_es_only_weights() -> np.ndarray:
    """F0: ES-only [1, 0, 0, 0] for order (es, vs, qs, tw)."""
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def f1_equal_three_weights() -> np.ndarray:
    """F1: Fixed equal weight over (ES, VS, TW) reproducing MVP-1.3 FCDM: [1/3, 1/3, 0, 1/3]."""
    return np.array([1.0 / 3.0, 1.0 / 3.0, 0.0, 1.0 / 3.0], dtype=np.float64)


def f2_equal_four_weights() -> np.ndarray:
    """F2: Fixed equal weight over all 4 scores (ES, VS, QS, TW): [1/4, 1/4, 1/4, 1/4]."""
    return np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
