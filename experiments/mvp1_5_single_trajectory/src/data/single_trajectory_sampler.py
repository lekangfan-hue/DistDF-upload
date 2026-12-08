"""Generate independent histories with exactly one observed future per context."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .dataset_splitter import Observations, assert_disjoint
from .mixed_regime_generator import RegimeFactory
from ..utils.reproducibility import output_dir, rng_for, sha256, write_json


def generate(seed: int, profile: str, config: dict) -> Path:
    factory = RegimeFactory.build(config["data"])
    split_config = config["split"]
    destination = output_dir("datasets", profile)
    target = destination / f"seed{seed}.npz"
    arrays = {}
    counts = {}
    offset = 0
    for split_id, (split, codes) in enumerate(split_config["regimes"].items()):
        count = split_config["sizes"][profile][split]
        regime = np.resize(np.asarray(codes, dtype="U4"), count)
        rng_for(seed, 110 + split_id).shuffle(regime)
        ids = np.arange(offset, offset + count, dtype=np.int64) + seed * 100_000
        offset += count
        history = np.empty((count, factory.history.history_length, factory.history.history_channels), np.float32)
        future = np.empty((count, config["data"]["forecast_length"], config["data"]["channels"]), np.float32)
        for code_index, code in enumerate(codes):
            mask = regime == code
            n = int(mask.sum())
            z = rng_for(seed, 1000 + split_id * 100 + code_index).integers(factory.history.n_states, size=n)
            x = factory.history.sample_histories(z, rng_for(seed, 2000 + split_id * 100 + code_index))
            history[mask] = x + factory.history_offset(code)
            generator = factory.generator(code, extrapolate=split == "extrapolation_test")
            future[mask] = generator.sample_futures_given_states(
                z, rng_for(seed, 3000 + split_id * 100 + code_index),
            )
        data = Observations(ids, history, future)
        arrays.update({f"{split}_{key}": getattr(data, key) for key in ("ids", "history", "future")})
        # The grouping sidecar is read only by the evaluation entry point.
        arrays[f"{split}_regime"] = regime
        counts[split] = {code: int(np.sum(regime == code)) for code in codes}
    with NamedTemporaryFile("wb", dir=destination, delete=False) as stream:
        temp = Path(stream.name)
        np.savez_compressed(stream, **arrays)
    temp.replace(target)
    write_json(destination / f"seed{seed}_manifest.json", {
        "seed": seed, "profile": profile, "shapes": {key: list(value.shape) for key, value in arrays.items()},
        "counts": counts, "future_draws_per_context": 1, "sha256": sha256(target),
        "history_amplitude": factory.history.signal_amplitude,
        "history_pilot_entropy": factory.history.pilot_norm_entropy,
        "latent_states_persisted": False, "oracle_labels_persisted": False,
    })
    return target


def observations(path: Path, split: str) -> Observations:
    with np.load(path, allow_pickle=False) as archive:
        return Observations(*(archive[f"{split}_{key}"] for key in ("ids", "history", "future")))


def grouping(path: Path, split: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        return archive[f"{split}_regime"]


def assert_dataset_isolation(path: Path, config: dict) -> None:
    split_observations = {split: observations(path, split) for split in config["split"]["regimes"]}
    entries = list(split_observations.items())
    for index, (name, sample) in enumerate(entries):
        for other_name, other in entries[index + 1:]:
            assert_disjoint(sample.ids, other.ids)
            if not {name, other_name}.intersection({"single_test", "extrapolation_test"}):
                if set(grouping(path, name)).intersection(grouping(path, other_name)):
                    raise ValueError("Training, validation and mixed test combinations overlap")
