#!/usr/bin/env python3
"""Run DCLF-MVP1 experiments (single dataset, single seed, or full 10-seed suite)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment_runner import load_config, run_full_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DCLF-MVP1 experiments.")
    parser.add_argument(
        "--config",
        type=str,
        default="experiment_config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional subset of datasets to run (e.g., dataset_a_trend).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of random seeds to run (e.g., 2026 2027).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if DONE checkpoint already exists.",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    cfg = load_config(cfg_path)

    run_full_experiment(
        cfg=cfg,
        project_root=PROJECT_ROOT,
        datasets=args.datasets,
        seeds=args.seeds,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
