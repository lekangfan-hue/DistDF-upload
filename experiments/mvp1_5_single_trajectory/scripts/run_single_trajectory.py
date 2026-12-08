"""Train and evaluate the preregistered study with a completed Pilot gate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
import torch

from experiments.mvp1_5_single_trajectory.src.data.single_trajectory_sampler import (
    assert_dataset_isolation, generate, observations,
)
from experiments.mvp1_5_single_trajectory.src.training.train_metric import train_models
from experiments.mvp1_5_single_trajectory.src.utils.reproducibility import (
    STUDY, load_config, output_dir, sha256, write_json,
)


def source_digest() -> str:
    digest = hashlib.sha256()
    for parent in ("config", "src"):
        for path in sorted((STUDY / parent).rglob("*")):
            if path.suffix in {".yaml", ".py"}:
                digest.update(str(path.relative_to(STUDY)).encode())
                digest.update(path.read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def require_pilot(config: dict, fingerprint: str) -> None:
    directory = output_dir("logs", "pilot")
    for seed in config["split"]["pilot_seeds"]:
        result = directory / f"seed{seed}_complete.json"
        if not result.is_file():
            raise RuntimeError(f"Pilot seed {seed} has not finished")
        checks = json.loads(result.read_text())
        if not checks.get("passed") or checks["source_sha256"] != fingerprint:
            raise RuntimeError(f"Pilot seed {seed} has not passed on the current source")


def run_seed(seed, profile, config, device, fingerprint):
    audit = output_dir("logs", "audit") / "previous_experiments.json"
    if not audit.exists():
        raise RuntimeError("Run audit_previous.py before the experiment")
    logs = output_dir("logs", profile)
    metrics = output_dir("metrics", profile)
    forecasts = output_dir("predictions", profile)
    completed = logs / f"seed{seed}_complete.json"
    data = output_dir("datasets", profile) / f"seed{seed}.npz"
    table = metrics / f"seed{seed}_per_query.csv.gz"
    predictions = forecasts / f"seed{seed}_predictions.npz"
    if not data.exists():
        data = generate(seed, profile, config)
    data_hash = sha256(data)
    if completed.exists():
        prior = json.loads(completed.read_text())
        if (
            prior["source_sha256"] == fingerprint and prior["data_sha256"] == data_hash
            and prior["passed"] and table.exists() and predictions.exists()
            and prior["output_sha256"] == {"metrics": sha256(table), "predictions": sha256(predictions)}
        ):
            print(f"seed={seed}: verified existing {profile} artifacts", flush=True)
            return

    assert_dataset_isolation(data, config)
    train, val = observations(data, "train"), observations(data, "validation")
    trained = train_models(train, val, seed, profile, config, device)
    # Load Oracle functionality only after checkpoint and validation selection are finalized.
    from experiments.mvp1_5_single_trajectory.src.evaluation.evaluate import evaluate

    scores, forecast_arrays, residuals = evaluate(data, train, val, trained, seed, profile, config, device)
    ess_error = float((scores["ess_observed"] - scores["target_ess"]).abs().max())
    epochs = pd.read_csv(logs / f"seed{seed}" / "M5_epochs.csv")
    gate_gradient = float(epochs["gate_gradient_norm"].max())
    training_ess_error = float(epochs["train_max_ess_error"].max())
    weight = scores.loc[scores["method"] == "M5", "weight_es"]
    floor = config["fusion"]["primary_lambda_min"]
    if max(ess_error, training_ess_error) > 0.02 or not gate_gradient > 0:
        raise AssertionError("The differentiable ESS or adaptive gate check failed")
    if not weight.between(floor - 1e-6, 1 - floor + 1e-6).all():
        raise AssertionError("The adaptive score weights violate their bounds")
    with NamedTemporaryFile("wb", dir=forecasts, delete=False) as stream:
        temp = Path(stream.name)
        np.savez_compressed(stream, **forecast_arrays)
    temp.replace(predictions)
    with NamedTemporaryFile("wb", dir=metrics, delete=False) as stream:
        temp = Path(stream.name)
        scores.to_csv(stream, index=False, compression={"method": "gzip", "mtime": 0})
    temp.replace(table)
    write_json(completed, {
        "seed": seed, "profile": profile, "passed": True,
        "source_sha256": fingerprint, "data_sha256": data_hash,
        "output_sha256": {"metrics": sha256(table), "predictions": sha256(predictions)},
        "rows": len(scores), "evaluation_max_ess_error": ess_error,
        "training_max_ess_error": training_ess_error, "gate_max_gradient_norm": gate_gradient,
        "oracle_cdf_residuals": residuals, "selected_global_validation": trained.selected_global,
        "device": str(device), "torch": torch.__version__,
    })
    print(f"seed={seed} {profile}: {len(scores)} query × method rows, checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    profiles = parser.add_mutually_exclusive_group(required=True)
    profiles.add_argument("--pilot", action="store_true")
    profiles.add_argument("--full", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = load_config()
    profile = "pilot" if args.pilot else "full"
    eligible = config["split"]["pilot_seeds" if args.pilot else "seeds"]
    seeds = args.seeds or eligible
    if not set(seeds).issubset(eligible):
        parser.error("A seed is outside the preregistered profile")
    fingerprint = source_digest()
    if args.full:
        require_pilot(config, fingerprint)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device,
    )
    for seed in seeds:
        run_seed(seed, profile, config, device, fingerprint)


if __name__ == "__main__":
    main()
