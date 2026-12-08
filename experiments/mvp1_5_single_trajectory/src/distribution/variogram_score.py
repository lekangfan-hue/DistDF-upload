"""Order-one, lag-balanced variogram features and scores."""
import torch

from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import build_variogram_pairs


def pair_spec(config: dict, future_length: int, channels: int, cross: bool = False):
    if config["variogram_order"] != 1:
        raise ValueError("The experiment uses order-one variogram moments")
    return build_variogram_pairs(
        future_length, channels, temporal_lags=config["temporal_lags"], normalize_per_lag=True,
        include_cross_variable=cross, cross_variable_weight=config["cross_variable_weight"],
    )


def variogram_features(futures: torch.Tensor, pairs) -> torch.Tensor:
    return (futures[:, pairs.idx_a] - futures[:, pairs.idx_b]).abs()


def variogram_error(weights, query_features, reference_features, pair_weights):
    return ((weights @ reference_features - query_features).square() * pair_weights).sum(-1)
