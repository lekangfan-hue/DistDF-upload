"""Read complete experiment output and export the planned contrasts."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd

from experiments.mvp1_5_single_trajectory.src.utils.reproducibility import load_config, output_dir, sha256


def read_results(profile, config):
    seeds = config["split"]["pilot_seeds" if profile == "pilot" else "seeds"]
    tables, checks = [], []
    for seed in seeds:
        path = output_dir("metrics", profile) / f"seed{seed}_per_query.csv.gz"
        check = json.loads((output_dir("logs", profile) / f"seed{seed}_complete.json").read_text())
        if not check["passed"] or check["output_sha256"]["metrics"] != sha256(path):
            raise ValueError(f"Invalid metrics for seed {seed}")
        table = pd.read_csv(path)
        if set(table.seed) != {seed} or len(table) != check["rows"]:
            raise ValueError(f"Incorrect seed or row count in {path}")
        checks.append(check)
        tables.append(table)
    if len({check["source_sha256"] for check in checks}) != 1:
        raise ValueError("Run manifests refer to different experiment versions")
    return pd.concat(tables, ignore_index=True), checks


def primary(frame, config):
    return frame[(frame["setting"] == "primary") & (frame["target_ess"] == config["primary_ess"])]


def parse_profile(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--pilot", action="store_true", help="Use the completed three-seed pilot")
    return "pilot" if parser.parse_args().pilot else "full"


def export_metric_ablation(frame, config, profile):
    part = primary(frame, config)
    path = output_dir("statistics", profile) / "es_vs_ablation_per_query.csv.gz"
    part[part["method"].isin(["M2", "M3", "M4", "M5", "M5_cross"])].to_csv(path, index=False)
    return path


def export_adaptive_fusion(frame, config, profile):
    part = primary(frame, config)
    groups = part[part.method.str.startswith("M5") | (part["method"] == "M4")]
    target = output_dir("statistics", profile)
    groups.to_csv(target / "adaptive_fusion_and_shuffle_per_query.csv.gz", index=False)
    moments = groups.groupby(["seed", "split", "method", "regime"]).agg(
        weight_mean=("weight_es", "mean"), weight_std=("weight_es", "std"),
        weight_min=("weight_es", "min"), weight_max=("weight_es", "max"),
        local_sw2=("local_sw2", "mean"), predictive_es=("predictive_es", "mean"),
        predictive_vs=("predictive_vs", "mean"), n_contexts=("id", "size"),
    ).reset_index()
    path = target / "adaptive_weight_stability.csv"
    moments.to_csv(path, index=False)
    return path


def export_ood_generalization(frame, config, profile):
    part = primary(frame, config)
    path = output_dir("statistics", profile) / "ood_generalization_per_query.csv.gz"
    part[part["split"].isin(["mixed_test", "extrapolation_test"])].to_csv(path, index=False)
    return path


def run_export(function, description):
    profile = parse_profile(description)
    config = load_config()
    frame, _ = read_results(profile, config)
    print(function(frame, config["evaluation"], profile))
