"""Evaluate the frozen training result on independent single-future test views."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..data.dataset_splitter import assert_disjoint, combine
from ..data.single_trajectory_sampler import grouping, observations
from ..distribution.energy_score import energy_score, pair_distances
from ..distribution.ess_controller import effective_sample_size
from ..distribution.local_distribution import estimate_distribution
from ..distribution.variogram_score import pair_spec, variogram_error, variogram_features
from ..metric.adaptive_metric import gate_features
from ..metric.euclidean_metric import squared_distance
from ..metric.history_encoder import time_features
from ..metric.stft_metric import stft_features
from ..training.train_adaptive_gate import context_weights
from ..utils.normalization import Standardizer
from ..utils.reproducibility import rng_for
from .local_sw2 import SlicedDistance, SortedReference
from .local_variogram import local_variogram_error
from .oracle_evaluation import AnalyticOracle
from .predictive_scores import coverage, marginal_crps
from .ranking_analysis import ranking_metrics
from .tail_error import local_tail_error

CORE = ("M0", "M1", "M2", "M3", "M4", "M5", "M6")
TEST_SPLITS = ("mixed_test", "single_test", "extrapolation_test")


def _tensor(values, device):
    return torch.as_tensor(values, dtype=torch.float32, device=device)


class EvaluationBank:
    def __init__(self, reference, query, candidates, distances, oracle, targets, pairs, cross, config, device):
        self.query = query
        self.ref_ids = reference.ids[candidates]
        self.reference = _tensor(reference.future[candidates].reshape(len(candidates), -1), device)
        self.observed = _tensor(query.future.reshape(len(query), -1), device)
        self.ref_energy = pair_distances(self.reference, self.reference)
        self.ref_energy.fill_diagonal_(0.0)
        self.cross_energy = pair_distances(self.observed, self.reference)
        self.reference_variograms = variogram_features(self.reference, pairs)
        self.observed_variograms = variogram_features(self.observed, pairs)
        self.reference_cross = variogram_features(self.reference, cross)
        self.observed_cross = variogram_features(self.observed, cross)
        self.pair_weights = _tensor(pairs.weights, device)
        self.cross_weights = _tensor(cross.weights, device)
        evaluation = config["evaluation"]
        self.sliced = SlicedDistance(
            self.reference, _tensor(oracle.directions, device), _tensor(oracle.probabilities, device),
            evaluation["projection_batch_size"],
        )
        self.marginal = SortedReference.from_values(self.reference)
        self.tail_levels = _tensor(config["scoring"]["tail_levels"], device)
        self.coverage_levels = _tensor(config["scoring"]["coverage_levels"], device)
        self.coverage_names = [f"coverage_{round(v * 100)}" for v in config["scoring"]["coverage_levels"]]
        self.targets = targets
        self.distances = {key: distance[:, candidates] for key, distance in distances.items()}
        self.batch_size = evaluation["query_batch_size"]

    def score(self, method, ess, predictive_weights, save_prediction):
        columns = []
        means, weights_out, tails_out = [], [], []
        for start in range(0, len(self.query), self.batch_size):
            q = slice(start, start + self.batch_size)
            forecast = estimate_distribution(
                self.distances[method][q], self.reference, ess, self.query.ids[q], self.ref_ids,
            )
            weights = forecast.weights
            masses, cdf = self.marginal.cumulative(weights)
            quantiles = self.marginal.quantiles_from_cdf(cdf, self.tail_levels)
            intervals = coverage(self.marginal, self.observed[q], cdf, self.coverage_levels)
            values = {
                "ess_observed": effective_sample_size(weights),
                "max_reference_weight": weights.amax(-1),
                "local_sw2": self.sliced(weights, self.targets.projected[q]),
                "local_variogram": local_variogram_error(
                    weights, self.targets.temporal_moments[q], self.reference_variograms, self.pair_weights,
                ),
                "local_variogram_cross_aux": local_variogram_error(
                    weights, self.targets.extended_moments[q], self.reference_cross, self.cross_weights,
                ),
                "tail_error": local_tail_error(quantiles, self.targets.marginal_tails[q]),
                "predictive_es": energy_score(weights, self.cross_energy[q], self.ref_energy),
                "predictive_vs": variogram_error(
                    weights, self.observed_variograms[q], self.reference_variograms, self.pair_weights,
                ),
                "predictive_vs_cross_aux": variogram_error(
                    weights, self.observed_cross[q], self.reference_cross, self.cross_weights,
                ),
                "marginal_crps": marginal_crps(self.marginal, self.observed[q], masses, cdf),
                **{name: intervals[:, i] for i, name in enumerate(self.coverage_names)},
            }
            columns.append(pd.DataFrame({name: value.cpu().numpy() for name, value in values.items()}))
            if save_prediction:
                means.append(forecast.mean.cpu().numpy())
                tails_out.append(quantiles.cpu().numpy())
                if method == "M5":
                    weights_out.append(weights.cpu().numpy())
        result = pd.concat(columns, ignore_index=True)
        if not np.isfinite(result.to_numpy()).all():
            raise FloatingPointError(f"Nonfinite predictive or Oracle score for {method}")
        result["weight_es"] = predictive_weights
        result["weight_vs"] = 1 - predictive_weights
        predictions = {}
        if save_prediction:
            predictions = {"mean": np.concatenate(means), "tail_quantiles": np.concatenate(tails_out)}
            if weights_out:
                predictions["weights"] = np.concatenate(weights_out)
        return result, predictions


def _distances(query, reference, learned, stft_scaler, config, device):
    time_q = _tensor(learned.time_scaler.transform(time_features(query.history)), device)
    ref_time = _tensor(learned.time_scaler.transform(time_features(reference.history)), device)
    freq_q = _tensor(stft_scaler.transform(stft_features(query.history, config["metric"]["stft"])), device)
    ref_freq = _tensor(stft_scaler.transform(stft_features(reference.history, config["metric"]["stft"])), device)
    gate_q = _tensor(learned.gate_scaler.transform(gate_features(query.history)), device)
    matrices = {"M0": squared_distance(time_q, ref_time), "M1": squared_distance(freq_q, ref_freq)}
    mixing = {"M0": np.nan, "M1": np.nan, "M6": np.nan, "M5_shuffled": np.nan}
    for name, model in learned.models.items():
        method = learned.methods[name]
        matrices[name] = squared_distance(model.encoder(time_q), model.encoder(ref_time))
        if name == "M5_shuffled":
            continue
        mixing[name] = (
            method.fixed if method.floor is None else context_weights(model, gate_q, method.floor).cpu().numpy()
        )
    return matrices, mixing


@torch.no_grad()
def evaluate(data_path, train, validation, learned, seed, profile, config, device):
    reference = combine(train, validation)
    regimes = np.concatenate([grouping(data_path, "train"), grouping(data_path, "validation")])
    n_ref = len(reference)
    stft_scaler = Standardizer.fit(stft_features(train.history, config["metric"]["stft"]))
    shape = train.future.shape[1:]
    pairs = pair_spec(config["scoring"], *shape)
    cross = pair_spec(config["scoring"], *shape, cross=True)
    evaluation = config["evaluation"]
    main_ess = evaluation["primary_ess"]
    oracle = AnalyticOracle(
        config["data"], evaluation, profile, seed, pairs, cross, config["scoring"]["tail_levels"], device,
    )
    reference_truth = oracle.targets(reference.history, regimes, marginal=False)
    residuals = {"reference": reference_truth.cdf_residual}
    reference_order = rng_for(seed, 6030).permutation(n_ref)
    tables, prediction_arrays = [], {"reference_ids": reference.ids}
    for split in TEST_SPLITS:
        query = observations(data_path, split)
        assert_disjoint(query.ids, reference.ids)
        by_regime = grouping(data_path, split)
        target = oracle.targets(query.history, by_regime, extrapolate=split == "extrapolation_test")
        residuals[split] = target.cdf_residual
        oracle_distance = oracle.geometry(target.projected, reference_truth.projected)
        distances, weights = _distances(query, reference, learned, stft_scaler, config, device)
        distances["M6"] = oracle_distance.square()
        prediction_arrays[f"{split}_context_ids"] = query.ids
        methods = list(CORE)
        if split != "extrapolation_test":
            methods.extend(name for name in learned.models if name.startswith("M5_"))
        splits_ess = evaluation["ess"] if split == "mixed_test" else [main_ess]
        full_conditions = [(method, ess) for ess in splits_ess for method in CORE]
        full_conditions.extend((method, main_ess) for method in methods if method not in CORE)
        scaling_sizes = evaluation["pilot_reference_sizes" if profile == "pilot" else "reference_sizes"]
        plans = [(np.arange(n_ref), "primary", full_conditions)]
        if split == "mixed_test":
            plans.extend((reference_order[:count], "reference_scaling", [(method, main_ess) for method in CORE])
                         for count in scaling_sizes)
        truth_cpu = oracle_distance.cpu().numpy()
        for indices, setting, conditions in plans:
            bank = EvaluationBank(reference, query, indices, distances, oracle, target, pairs, cross, config, device)
            for method, ess in conditions:
                primary = setting == "primary" and ess == main_ess
                table, forecasts = bank.score(method, ess, weights[method], save_prediction=primary)
                if primary:
                    for key, values in forecasts.items():
                        prediction_arrays[f"{split}_{method}_{key}"] = values
                    ranking = ranking_metrics(bank.distances[method].cpu().numpy(), truth_cpu, evaluation["recall_k"])
                    for name, value in ranking.items():
                        table[name] = value
                table = table.assign(
                    seed=seed, split=split, regime=by_regime, id=query.ids,
                    method=method, target_ess=ess, reference_size=len(indices), setting=setting,
                )
                tables.append(table)
        print(f"seed={seed} completed {split} with CDF residual {target.cdf_residual:.3g}", flush=True)

    if max(residuals.values()) > evaluation["oracle_cdf_tolerance"]:
        raise FloatingPointError(f"Analytic Oracle CDF residual exceeded tolerance: {residuals}")
    return pd.concat(tables, ignore_index=True), prediction_arrays, residuals
