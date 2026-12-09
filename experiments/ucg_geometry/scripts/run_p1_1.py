"""Run UCG P1.1 and retain independent-repeat and observational evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.ucg_geometry.src.p11_estimators import distances
from experiments.ucg_geometry.src.p11_metrics import assess, votes
from experiments.ucg_geometry.src.p11_simulation import (
    TEST_SPLITS, build_oracle, factorial, observational, partition, read_observations, roles,
)
from experiments.mvp1_5_single_trajectory.src.utils.reproducibility import write_json


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint() -> str:
    sha = hashlib.sha256((STUDY / "configs/p1_1.yaml").read_bytes())
    for path in sorted((STUDY / "src").glob("p11_*.py")):
        sha.update(path.read_bytes())
    sha.update(Path(__file__).read_bytes())
    return sha.hexdigest()


def _scores(table, truth, coarse, profile, config):
    return assess(table, truth, coarse, profile["candidates"], config["gap_cutoffs"],
                  config["reliability_bins"], config["interval_coverage"])


def run_seed(seed, profile_name, config, baseline, signature, output):
    profile = config[profile_name]
    done_path = output / f"seed{seed}_done.json"
    raw_path = output / f"seed{seed}_distances.npz"
    metrics_path = output / f"seed{seed}_queries.csv.gz"
    if done_path.exists() and raw_path.exists() and metrics_path.exists():
        done = json.loads(done_path.read_text())
        if done["fingerprint"] == signature and done["distances_sha256"] == checksum(raw_path) and done["queries_sha256"] == checksum(metrics_path):
            print(f"{profile_name} seed {seed} verified existing artifacts", flush=True)
            return

    frozen = STUDY / "manifests/original_files_sha256.csv"
    records = read_observations(baseline, profile_name, seed, frozen)
    bank_count = config["bank_count"]
    reference_hist, reference_future, bank_ids = partition(records, profile, bank_count, seed)
    oracle = build_oracle(config, profile, seed)
    query_count = profile["queries"]
    tables, panels = [], []
    raw = {"observational_bank_context_ids": bank_ids, "directions": oracle.directions,
           "probabilities": oracle.probabilities}
    for split in TEST_SPLITS:
        labels = records[f"{split}_regime"]
        extr = split == "extrapolation_test"
        for regime in sorted(set(labels)):
            index = np.flatnonzero(labels == regime)
            regime_index = len(panels)
            q, r = roles(seed, len(index), query_count, bank_count, profile["candidates"], regime_index)
            roster = index[np.concatenate([q, r.flatten()])]
            histories = records[f"{split}_history"][roster]
            ids = records[f"{split}_ids"][roster]
            # Build all estimators before reading Oracle target quantiles or gap strata.
            estimators = []
            for bank in range(bank_count):
                subset = np.concatenate([np.arange(query_count), query_count + bank * profile["candidates"] + np.arange(profile["candidates"])])
                x = histories[subset]
                single = observational(x, reference_hist[bank], reference_future[bank], oracle.directions,
                                       oracle.probabilities, query_count, config["kernel_ess"], profile, seed,
                                       regime_index, bank)
                synthetic = factorial(oracle, x, regime, extr, query_count, profile, seed, regime_index, bank)
                estimators.append((bank, subset, single, synthetic))
            target = oracle.targets(histories, np.repeat(regime, len(histories)), extrapolate=extr, marginal=False)
            if target.cdf_residual > 1e-5:
                raise ValueError(f"Oracle CDF residual {target.cdf_residual:g} for {split}/{regime}")
            quantiles = target.projected.numpy()
            half = (quantiles[..., ::2] + quantiles[..., 1::2]) * 0.5
            panels.append({"index": regime_index, "split": split, "regime": regime, "cdf_residual": target.cdf_residual})
            for bank, subset, single, synthetic in estimators:
                truth = distances(quantiles[subset], query_count)
                coarse = distances(half[subset], query_count)
                key = f"c{regime_index}_b{bank}"
                raw[f"{key}_contexts"] = ids[subset]
                raw[f"{key}_oracle"] = truth
                raw[f"{key}_oracle_coarse"] = coarse
                design = [("single_observed", 0, 1, single)]
                design.extend(("factorial", m, r, table) for (m, r), table in synthetic.items())
                for protocol, m, r, table in design:
                    prefix = f"{key}_m{m}_r{r}"
                    raw.update({f"{prefix}_{name}": values.astype(np.float32) for name, values in table.items()})
                    rows = pd.DataFrame(_scores(table, truth, coarse, profile, config))
                    tables.append(rows.assign(
                        seed=seed, bank=bank, protocol=protocol, M=m, R=r, split=split, regime=regime,
                        regime_index=regime_index, query_id=ids[subset][rows["query"]],
                    ))
            print(f"{profile_name} seed {seed} {split}/{regime} complete", flush=True)
    merged = pd.concat(tables, ignore_index=True)
    with NamedTemporaryFile("wb", dir=output, delete=False) as stream:
        raw_temp = Path(stream.name)
        np.savez_compressed(stream, **raw)
    raw_temp.replace(raw_path)
    with NamedTemporaryFile("wb", dir=output, delete=False) as stream:
        metric_temp = Path(stream.name)
        merged.to_csv(stream, index=False, compression={"method": "gzip", "mtime": 0})
    metric_temp.replace(metrics_path)
    write_json(done_path, {
        "seed": seed, "profile": profile_name, "source_profile": profile_name, "fingerprint": signature,
        "baseline": config["baseline"], "p0": config["p0"], "rows": len(merged),
        "distances_sha256": checksum(raw_path), "queries_sha256": checksum(metrics_path),
        "regimes": panels, "reference_banks": bank_ids.tolist(),
        "rng": "SeedSequence([seed, 1107, *role]); role keys in p11_simulation.py",
        "oracle_roles": "Synthetic draws within factorial evaluation and separate population scoring",
        "observational_future_per_donor": 1,
        "observational_test_future_read": False,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "torch": torch.__version__, "pandas": pd.__version__},
    })
    print(f"{profile_name} seed {seed} verified {len(merged)} bank/query result rows", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pilot", "full"), required=True)
    parser.add_argument("--baseline-root", type=Path, default=ROOT.parent / "DistDF-mvp1-5-adaptive")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load((STUDY / "configs/p1_1.yaml").read_text())
    subprocess.run(["git", "merge-base", "--is-ancestor", config["p0"], "HEAD"], cwd=ROOT, check=True)
    profile = config[args.profile]
    selected = args.seeds or profile["seeds"]
    if not set(selected).issubset(profile["seeds"]):
        parser.error("Seeds must be predeclared in the chosen profile")
    torch.set_num_threads(2)
    signature = fingerprint()
    output = STUDY / "outputs" / "p1_1" / args.profile
    output.mkdir(parents=True, exist_ok=True)
    if args.profile == "full":
        pilot = output.parent / "pilot"
        for seed in config["pilot"]["seeds"]:
            if json.loads((pilot / f"seed{seed}_done.json").read_text())["fingerprint"] != signature:
                raise ValueError("Complete the Pilot using this code version before running full")
    if not args.summarize_only:
        for seed in selected:
            run_seed(seed, args.profile, config, args.baseline_root.resolve(), signature, output)
    if args.summarize_only or set(selected) == set(profile["seeds"]):
        from p1_1_report import generate_report
        frames = []
        for seed in profile["seeds"]:
            meta = json.loads((output / f"seed{seed}_done.json").read_text())
            table = output / f"seed{seed}_queries.csv.gz"
            if meta["fingerprint"] != signature or checksum(table) != meta["queries_sha256"]:
                raise ValueError(f"Stale summary input for seed {seed}")
            frames.append(pd.read_csv(table))
        generate_report(pd.concat(frames, ignore_index=True), output, STUDY, config, args.profile)


if __name__ == "__main__":
    main()
