"""Pilot and formal panels with separate observational and simulation-only paths."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from experiments.mvp1_5_single_trajectory.src.evaluation.oracle_evaluation import AnalyticOracle
from experiments.mvp1_5_single_trajectory.src.utils.reproducibility import load_config

from .p11_estimators import ObservedBank, bank_counts, distances, empirical_quantiles, trajectory_draws

TEST_SPLITS = ("single_test", "mixed_test", "extrapolation_test")
METHODS = ("Bootstrap", "Subsampling", "Ensemble")


def stream(seed: int, *role: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, 1107, *role]))


def read_observations(root: Path, profile: str, seed: int, frozen: Path) -> dict[str, np.ndarray]:
    relative = f"experiments/mvp1_5_single_trajectory/outputs/datasets/{profile}/seed{seed}.npz"
    with frozen.open(newline="") as fd:
        hashes = [row["sha256"] for row in csv.DictReader(fd) if row["path"] == relative and row["source"] == "distdf_adaptive"]
    archive = root / relative
    if len(hashes) != 1 or hashlib.sha256(archive.read_bytes()).hexdigest() != hashes[0]:
        raise ValueError(f"Missing or altered archived observations: {relative}")
    # The held-out observed futures stay in the archive.
    keys = [f"{split}_{kind}" for split in ("train", "validation") for kind in ("history", "future", "ids")]
    keys.extend(f"{split}_{kind}" for split in TEST_SPLITS for kind in ("history", "regime", "ids"))
    with np.load(archive, allow_pickle=False) as data:
        return {key: data[key] for key in keys}


def partition(
    records: dict, profile: dict, banks: int, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    history = np.concatenate([records[f"{split}_history"] for split in ("train", "validation")])
    future = np.concatenate([records[f"{split}_future"] for split in ("train", "validation")])
    ids = np.concatenate([records[f"{split}_ids"] for split in ("train", "validation")])
    query_ids = np.concatenate([records[f"{split}_ids"] for split in TEST_SPLITS])
    required = banks * 2 * profile["donor_bank_size"]
    if len(set(ids)) != len(ids) or np.intersect1d(ids, query_ids).size or required > len(ids):
        raise ValueError("Insufficient or overlapping observational source IDs")
    index = stream(seed, 1).permutation(len(ids))[:required]
    roster = index.reshape(banks, 2, profile["donor_bank_size"])
    return history[roster], future[roster], ids[roster]


def roles(seed: int, count: int, queries: int, banks: int, candidates: int, cell: int) -> tuple[np.ndarray, np.ndarray]:
    if count < queries + banks * candidates:
        raise ValueError("Insufficient independent test contexts for this regime")
    permutation = stream(seed, 2, cell).permutation(count)
    return permutation[:queries], permutation[queries:queries + banks * candidates].reshape(banks, candidates)


def build_oracle(config: dict, profile: dict, seed: int) -> AnalyticOracle:
    baseline = load_config()
    settings = {
        "projection_seed": config["projection_seed"],
        "oracle": {"p11": {"projections": profile["projections"], "quantiles": profile["quantiles"], "cdf_grid": 16385}},
    }
    return AnalyticOracle(baseline["data"], settings, "p11", seed, None, None, (), torch.device("cpu"))


def project(trajectories: np.ndarray, directions: np.ndarray) -> np.ndarray:
    return trajectories.reshape(*trajectories.shape[:-2], -1) @ directions.T


def simulate_futures(
    oracle: AnalyticOracle, evidence: np.ndarray, regime: str, extrapolate: bool,
    clouds: int, size: int, rng: np.random.Generator,
) -> np.ndarray:
    """Independent complete futures conditional on one fixed evidence array."""
    generator = oracle.factory.generator(regime, extrapolate)
    weights = oracle.factory.history.posterior_prob(evidence - oracle.factory.history_offset(regime))
    cutpoints = np.cumsum(weights, axis=-1)
    states = (rng.random((len(evidence), clouds * size, 1)) >= cutpoints[:, None, :-1]).sum(axis=-1)
    futures = generator.sample_futures_given_states(states.reshape(-1), rng)
    return project(futures.reshape(clouds * size * len(evidence), *futures.shape[1:]), oracle.directions).reshape(
        len(evidence), clouds, size, len(oracle.directions),
    ).swapaxes(0, 1)


def factorial(
    oracle: AnalyticOracle, anchors: np.ndarray, regime: str, extrapolate: bool,
    queries: int, profile: dict, seed: int, panel: int, bank: int,
) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    """Nested measurement-noise and future-trajectory repetitions for a frozen target."""
    hist_budget, future_budget = profile["history_budget"], profile["future_budget"]
    evidence_shape = (profile["history_repeats"], max(hist_budget), *anchors.shape)
    noise = stream(seed, 3, panel, bank).standard_normal(evidence_shape)
    noise *= oracle.factory.history.noise_std_per_channel[None, None, None, None, :]
    observations = noise + anchors[None, None]
    result = {(m, r): {} for m in hist_budget for r in future_budget}
    voters = profile["ensemble_draws"]
    heldouts = profile["heldout_clouds"]
    draws = profile["bootstrap_draws"]
    p = oracle.probabilities
    for m in hist_budget:
        for h, repeated in enumerate(observations):
            evidence = repeated[:m].mean(axis=0)
            # Separate roles prevent a repeat scored as held-out from supplying vote inputs.
            samples = simulate_futures(oracle, evidence, regime, extrapolate, voters, max(future_budget),
                                       stream(seed, 4, panel, bank, m, h))
            evaluation = simulate_futures(oracle, evidence, regime, extrapolate, heldouts, max(future_budget),
                                          stream(seed, 5, panel, bank, m, h))
            for r in future_budget:
                shared = samples[:, :, :r]
                outcomes = distances(empirical_quantiles(evaluation[:, :, :r], p), queries)
                estimates = {
                    "point": distances(empirical_quantiles(shared[0], p), queries),
                    "Bootstrap": distances(empirical_quantiles(
                        trajectory_draws(shared[0], draws, stream(seed, 6, panel, bank, m, r, h), True), p), queries),
                    "Subsampling": distances(empirical_quantiles(
                        trajectory_draws(shared[0], draws, stream(seed, 7, panel, bank, m, r, h), False), p), queries),
                    "Ensemble": distances(empirical_quantiles(shared, p), queries),
                    "heldout": outcomes,
                }
                for label, value in estimates.items():
                    result[m, r].setdefault(label, []).append(value)
    return {condition: {key: np.asarray(values) for key, values in table.items()} for condition, table in result.items()}


def observational(
    anchors: np.ndarray, history: np.ndarray, futures: np.ndarray, directions: np.ndarray, p: np.ndarray,
    queries: int, ess: int, profile: dict, seed: int, cell: int, bank: int,
) -> dict[str, np.ndarray]:
    """Use only the two disjoint rosters' observed one-future records."""
    primary = ObservedBank(anchors, history[0], project(futures[0], directions), ess)
    independent = ObservedBank(anchors, history[1], project(futures[1], directions), ess)
    whole = np.ones((1, primary.size), dtype=np.int32)
    return {
        "point": distances(primary.quantiles(whole, p), queries),
        "heldout": distances(independent.quantiles(whole, p), queries)[:, None],
        **{method: distances(primary.quantiles(counts, p), queries)[None]
           for method, counts in bank_counts(primary.size, profile["bootstrap_draws"],
                                             profile["ensemble_draws"], stream(seed, 8, cell, bank))},
    }
