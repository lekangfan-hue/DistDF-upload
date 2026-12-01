#!/usr/bin/env python3
"""Run DCLF-MVP1.1 formal experiments across scenarios and random seeds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.experiment_runner import (
    load_mvp1_1_config,
    run_all_mvp1_1_experiments,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DCLF-MVP1.1 formal experiments.")
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/mvp1_1/config/mvp1_1.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument("--scenarios", nargs="+", default=None, help="Optional subset of scenarios.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Optional subset of seeds.")
    parser.add_argument("--force", action="store_true", help="Re-run completed (scenario, seed) tasks.")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = load_mvp1_1_config(cfg_path)

    manifest = run_all_mvp1_1_experiments(
        cfg=cfg,
        repo_root=REPO_ROOT,
        scenarios=args.scenarios,
        seeds=args.seeds,
        force=args.force,
    )
    return 0 if manifest["is_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
