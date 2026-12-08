"""Generate and audit the predeclared single-future datasets."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.mvp1_5_single_trajectory.src.data.single_trajectory_sampler import (
    assert_dataset_isolation, generate,
)
from experiments.mvp1_5_single_trajectory.src.utils.reproducibility import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--full", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    config = load_config()
    profile = "pilot" if args.pilot else "full"
    seeds = config["split"]["pilot_seeds" if args.pilot else "seeds"]
    for seed in args.seeds or seeds:
        if seed not in seeds:
            parser.error(f"Seed {seed} is outside the {profile} specification")
        path = generate(seed, profile, config)
        assert_dataset_isolation(path, config)
        print(path, flush=True)


if __name__ == "__main__":
    main()
