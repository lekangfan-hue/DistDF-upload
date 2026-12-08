"""Five-fold, single-future training with standalone validation and checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

from ..data.dataset_splitter import Observations, assert_disjoint
from ..distribution.adaptive_fusion import fusion_loss
from ..distribution.energy_score import energy_score, pair_distances
from ..distribution.ess_controller import effective_sample_size
from ..distribution.local_distribution import estimate_distribution
from ..distribution.variogram_score import pair_spec, variogram_error, variogram_features
from ..metric.adaptive_metric import AdaptiveMetric, gate_features
from ..metric.euclidean_metric import squared_distance
from ..metric.history_encoder import time_features
from ..utils.normalization import Standardizer
from ..utils.reproducibility import output_dir, seed_torch, write_json
from .cross_fitting import make_folds
from .train_adaptive_gate import context_weights, shuffled_weights
from .validation import ValidationCheckpoint


@dataclass(frozen=True)
class Method:
    name: str
    fixed: float = 0.5
    floor: float | None = None
    cross: bool = False


@dataclass
class ScoreBlock:
    query_features: torch.Tensor
    reference_features: torch.Tensor
    query_distances: torch.Tensor
    reference_distances: torch.Tensor
    pair_weights: torch.Tensor

    def score(self, weights: torch.Tensor, where=slice(None)):
        return (
            energy_score(weights, self.query_distances[where], self.reference_distances),
            variogram_error(weights, self.query_features[where], self.reference_features, self.pair_weights),
        )


@dataclass
class TrainingResult:
    models: dict[str, AdaptiveMetric]
    methods: dict[str, Method]
    time_scaler: Standardizer
    gate_scaler: Standardizer
    scales: tuple[float, float]
    selected_global: str


def _float(values, device):
    return torch.as_tensor(values, dtype=torch.float32, device=device)


def _cached_scores(train_y, val_y, folds, pairs, device):
    train_features = variogram_features(train_y, pairs)
    val_features = variogram_features(val_y, pairs)
    pair_weights = _float(pairs.weights, device)
    train_distance = pair_distances(train_y, train_y)
    train_distance.fill_diagonal_(0.0)
    val_distance = pair_distances(val_y, train_y)
    blocks = [
        ScoreBlock(
            train_features[fold.query], train_features[fold.reference],
            train_distance[fold.query][:, fold.reference],
            train_distance[fold.reference][:, fold.reference], pair_weights,
        )
        for fold in folds
    ]
    validation = ScoreBlock(val_features, train_features, val_distance, train_distance, pair_weights)
    with torch.no_grad():
        fold_values = [
            block.score(torch.full_like(block.query_distances, 1.0 / len(block.reference_features)))
            for block in blocks
        ]
        scales = tuple(max(float(torch.cat(values).mean().item()), 1e-8) for values in zip(*fold_values))
    return blocks, validation, scales


def _atomic_checkpoint(path: Path, content: dict) -> None:
    with NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        torch.save(content, stream)
    temporary.replace(path)


def train_models(
    train: Observations, validation: Observations, seed: int, profile: str, config: dict, device,
) -> TrainingResult:
    """Only the training and validation observation views enter this function."""
    assert_disjoint(validation.ids, train.ids)
    seed_torch(seed)
    metric, fusion = config["metric"], config["fusion"]
    train_size = len(train)
    folds = make_folds(train.ids, seed, size=config["split"]["folds"])
    time_scaler = Standardizer.fit(time_features(train.history))
    gate_scaler = Standardizer.fit(gate_features(train.history))
    train_x = _float(time_scaler.transform(time_features(train.history)), device)
    valid_x = _float(time_scaler.transform(time_features(validation.history)), device)
    train_g = _float(gate_scaler.transform(gate_features(train.history)), device)
    train_y = _float(train.future.reshape(train_size, -1), device)
    val_y = _float(validation.future.reshape(len(validation), -1), device)
    length, channels = train.future.shape[1:]
    cached = {
        cross: _cached_scores(train_y, val_y, folds, pair_spec(config["scoring"], length, channels, cross), device)
        for cross in (False, True)
    }
    common_scales = cached[False][-1]
    config_methods = [
        Method("M2", fixed=1.0), Method("M3", fixed=0.0), Method("M4"),
        Method("M5", floor=fusion["primary_lambda_min"]),
        *[
            Method(f"M5_floor_{floor:g}", floor=floor)
            for floor in fusion["lambda_min_values"] if floor != fusion["primary_lambda_min"]
        ],
        Method("M5_cross", floor=fusion["primary_lambda_min"], cross=True),
        *[
            Method(f"fixed_{mixing:g}", fixed=mixing)
            for mixing in fusion["fixed_validation_grid"] if mixing != 0.5
        ],
        Method("M5_shuffled"),
    ]
    ess = metric["train_ess"]
    model_path = output_dir("checkpoints", profile) / f"seed{seed}"
    log_path = output_dir("logs", profile) / f"seed{seed}"
    model_path.mkdir(exist_ok=True)
    log_path.mkdir(exist_ok=True)
    models, method_specs, validation_scores = {}, {}, {}
    shuffle = None
    permutation = None
    fold_audit = [{
        "query_ids": train.ids[fold.query].tolist(),
        "reference_ids": train.ids[fold.reference].tolist(),
    } for fold in folds]

    for method in config_methods:
        seed_torch(seed)
        model = AdaptiveMetric(train_x.shape[1], train_g.shape[1], metric, method.floor is not None).to(device)
        groups = [{"params": model.encoder.parameters()}]
        if model.gate is not None:
            groups.append({"params": model.gate.parameters(), "lr": metric["gate_learning_rate"]})
        optimizer = torch.optim.AdamW(groups, lr=metric["learning_rate"], weight_decay=metric["weight_decay"])
        blocks, val_block, scales = cached[method.cross]
        checkpoint = ValidationCheckpoint(metric["min_delta"])
        records = []

        @torch.no_grad()
        def validate(epoch: int, train_loss: float | None, grad_norm: float | None,
                     gate_grad_norm: float | None, max_ess_delta: float | None) -> None:
            model.eval()
            distribution = estimate_distribution(
                squared_distance(model.encoder(valid_x), model.encoder(train_x)),
                train_y, ess, validation.ids, train.ids,
            )
            ves, vvs = val_block.score(distribution.weights)
            value, improved = checkpoint.observe(model, epoch, ves, vvs, scales)
            records.append({
                "epoch": epoch, "train_loss": train_loss, "gradient_norm": grad_norm,
                "gate_gradient_norm": gate_grad_norm, "train_max_ess_error": max_ess_delta,
                "validation_energy": ves.mean().item(), "validation_variogram": vvs.mean().item(),
                "validation_common_loss": value, "checkpoint": improved,
            })

        validate(0, None, None, None, None)
        for epoch in range(1, metric["epochs"][profile] + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total = torch.zeros((), device=device)
            max_ess_error = torch.zeros((), device=device)
            for fold, block in zip(folds, blocks, strict=True):
                for start in range(0, len(fold.query), metric["batch_size"]):
                    where = slice(start, start + metric["batch_size"])
                    query = fold.query[where]
                    distribution = estimate_distribution(
                        squared_distance(model.encoder(train_x[query]), model.encoder(train_x[fold.reference])),
                        train_y[fold.reference], ess, train.ids[query], train.ids[fold.reference],
                    )
                    score_es, score_vs = block.score(distribution.weights, where)
                    mixing = method.fixed
                    if method.floor is not None:
                        mixing = context_weights(model, train_g[query], method.floor)
                    elif method.name == "M5_shuffled":
                        mixing = shuffle[query]
                    loss = fusion_loss(score_es, score_vs, mixing, scales).sum() / train_size
                    loss.backward()
                    total += loss.detach()
                    error = torch.abs(effective_sample_size(distribution.weights.detach()) - ess).amax()
                    max_ess_error = torch.maximum(max_ess_error, error)
            grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), metric["gradient_clip"], error_if_nonfinite=True,
            )
            gate_norm = None
            if model.gate is not None:
                gate_norm = float(torch.stack([p.grad.norm().square() for p in model.gate.parameters()]).sum().sqrt().item())
            optimizer.step()
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite training loss in {method.name}")
            validate(epoch, float(total.item()), float(grad.item()), gate_norm, float(max_ess_error.item()))
            if epoch - checkpoint.epoch >= metric["patience"]:
                break

        model.load_state_dict(checkpoint.state)
        model.eval()
        models[method.name] = model
        method_specs[method.name] = method
        validation_scores[method.name] = checkpoint.value
        if method.name == "M5":
            with torch.no_grad():
                shuffle, permutation = shuffled_weights(context_weights(model, train_g, method.floor), seed)
        pd.DataFrame(records).to_csv(log_path / f"{method.name}_epochs.csv", index=False)
        _atomic_checkpoint(model_path / f"{method.name}.pt", {
            "model": checkpoint.state, "best_epoch": checkpoint.epoch, "validation_loss": checkpoint.value,
            "method": method.__dict__, "time_center": torch.from_numpy(time_scaler.center),
            "time_scale": torch.from_numpy(time_scaler.scale), "gate_center": torch.from_numpy(gate_scaler.center),
            "gate_scale": torch.from_numpy(gate_scaler.scale), "score_scales": scales,
        })
        print(f"seed={seed} method={method.name} epoch={checkpoint.epoch} val={checkpoint.value:.6f}", flush=True)

    eligible_global = ["M4" if weight == 0.5 else f"fixed_{weight:g}" for weight in fusion["fixed_validation_grid"]]
    selected_global = min(eligible_global, key=validation_scores.__getitem__)
    models["M5_global"] = models[selected_global]
    method_specs["M5_global"] = method_specs[selected_global]
    write_json(log_path / "training_audit.json", {
        "folds": fold_audit,
        "all_training_contexts_scored_once_per_epoch": True,
        "trained_with_oracle": False, "gate_inputs": "history-only summary features",
        "validation_reference": "training", "validation_gradients": False,
        "test_access": False, "augmentation_futures": 0,
        "score_scales_train_only": list(common_scales),
        "selected_global": selected_global, "validation_losses": validation_scores,
        "shuffle_permutation": permutation.tolist(),
    })
    return TrainingResult(models, method_specs, time_scaler, gate_scaler, common_scales, selected_global)
