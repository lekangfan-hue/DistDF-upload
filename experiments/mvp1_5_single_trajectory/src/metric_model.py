"""Metric model wrapper reusing MVP-1.3 UnifiedMetricNet and MVP-1.1 fixed distances."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch

from experiments.mvp1_1.src.metric_methods import compute_method_distance_matrix
from experiments.mvp1_3_structure_scoring.src.metric.metric_model import (
    UnifiedMetricNet,
)


def create_mvp1_5_metric_net(model_cfg: Dict[str, Any], input_dim: int) -> UnifiedMetricNet:
    """Instantiate exact MVP-1.3 UnifiedMetricNet (input_dim=368, hidden=128, embed=32, dropout=0.0)."""
    return UnifiedMetricNet(
        input_dim=int(input_dim),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        embedding_dim=int(model_cfg.get("embedding_dim", 32)),
        dropout=float(model_cfg.get("dropout", 0.0)),
    )


def compute_fixed_or_learned_distance_matrix(
    method: str,
    query_bundle: Any,
    ref_bundle: Any,
    x_query: np.ndarray,
    x_ref: np.ndarray,
    model: Optional[UnifiedMetricNet] = None,
    oracle_dist_matrix: Optional[np.ndarray] = None,
    device: torch.device = torch.device("cpu"),
) -> Optional[np.ndarray]:
    """Compute (N_q, N_r) float64 distance matrix for M0-M7 and ablation models.

    Returns None for M7_uniform (which uses fixed uniform weights 1/N_ref).
    """
    if method == "M0_euclidean":
        return compute_method_distance_matrix("euclidean", query_bundle, ref_bundle)
    if method == "M1_stft":
        return compute_method_distance_matrix("stft", query_bundle, ref_bundle)
    if method == "M2_concat_euclidean":
        return compute_method_distance_matrix("concat_euclidean", query_bundle, ref_bundle)
    if method == "M6_posterior_oracle":
        if oracle_dist_matrix is None:
            raise ValueError("oracle_dist_matrix required for M6_posterior_oracle")
        return np.asarray(oracle_dist_matrix, dtype=np.float64)
    if method == "M7_uniform":
        return None
    if model is None:
        raise ValueError(f"Trained UnifiedMetricNet required for learned method={method}")
    return model.pairwise_distance_matrix(x_query, x_ref, device=device, return_sqrt=False)


def normalize_distance_rows_median(dist_matrix: np.ndarray, eps: float = 1.0e-8) -> np.ndarray:
    """Per-query median normalization matching Section 6.2: d_norm_ij = d_ij / (median_j(d_ij) + eps)."""
    d = np.asarray(dist_matrix, dtype=np.float64)
    med = np.median(d, axis=1, keepdims=True)
    return d / (med + float(eps))
