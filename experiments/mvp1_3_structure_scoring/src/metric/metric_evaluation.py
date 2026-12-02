"""Unified distance computation & full evaluation wrapper for all 8 methods + controls."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from experiments.mvp1_1.src.metric_methods import compute_method_distance_matrix
from experiments.mvp1_2_oracle_validation.src.metric_re_evaluation import (
    load_mvp1_1_saved_weights,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.distribution_evaluation import (
    evaluate_local_distribution_suite,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.local_distribution import (
    compute_full_softmax_weights,
    compute_matched_neff_weights,
    select_best_tau_on_validation,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.neighbor_evaluation import (
    compute_full_alignment_suite,
)
from experiments.mvp1_3_structure_scoring.src.metric.metric_model import (
    UnifiedMetricNet,
    bundle_to_feature_matrix,
)


def load_unified_metric_model(
    ckpt_path: Path,
    device: torch.device,
) -> UnifiedMetricNet:
    """Load saved UnifiedMetricNet checkpoint."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = UnifiedMetricNet(
        input_dim=int(payload["input_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        embedding_dim=int(payload["embedding_dim"]),
        dropout=float(payload.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def compute_mvp1_3_distance_matrix(
    method: str,
    query_bundle,
    ref_bundle,
    oracle_dist_matrix: np.ndarray,
    mvp1_1_weights_dir: Path,
    mvp1_3_ckpt_dir: Path,
    scenario: str,
    seed: int,
    use_stft: bool,
    device: torch.device,
) -> np.ndarray:
    """Compute pairwise distance matrix (N_query, N_ref) for M0..M7, mean_only_control, or posterior_oracle.

    For M0 (euclidean) and M1 (mse_metric): uses exact preserved MVP-1.1/1.2 formula and weights.
    For M2..M7 & mean_only_control: uses sqrt(d_theta) = ||A_theta(h_i - h_j)||_2 so Softmax
    temperature scaling is on comparable L2 units (monotonic transform of d_theta -> identical ranking).
    """
    if method == "euclidean":
        return compute_method_distance_matrix("euclidean", query_bundle, ref_bundle)
    if method == "mse_metric":
        params = load_mvp1_1_saved_weights(mvp1_1_weights_dir, scenario, seed, "mse_metric")
        return compute_method_distance_matrix("mse_metric", query_bundle, ref_bundle, learned_params=params)
    if method == "posterior_oracle":
        return np.asarray(oracle_dist_matrix, dtype=np.float64)

    ckpt_path = mvp1_3_ckpt_dir / f"{scenario}_seed{seed}_{method}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Trained metric checkpoint not found: {ckpt_path}")
    model = load_unified_metric_model(ckpt_path, device=device)
    xq = bundle_to_feature_matrix(query_bundle, use_stft=use_stft)
    xr = bundle_to_feature_matrix(ref_bundle, use_stft=use_stft)
    return model.pairwise_distance_matrix(xq, xr, device=device, return_sqrt=True)
