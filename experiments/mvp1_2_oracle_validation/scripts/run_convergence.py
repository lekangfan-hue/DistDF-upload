#!/usr/bin/env python3
"""Phase 3: Run Analytic Posterior Oracle numerical convergence experiments (Groups A & B)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.data_generators import build_calibrated_history_model
from experiments.mvp1_2_oracle_validation.src.oracle_validation import (
    run_oracle_convergence_study,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DCLF-MVP1.2 Oracle convergence study.")
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/mvp1_2_oracle_validation/config/oracle_validation.yaml",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(REPO_ROOT / cfg["experiment"]["mvp1_1_config"], "r", encoding="utf-8") as f:
        mvp1_1_cfg = yaml.safe_load(f)

    out_dir = REPO_ROOT / cfg["experiment"]["output_dir"]
    hm = build_calibrated_history_model(mvp1_1_cfg["data"])
    res = run_oracle_convergence_study(cfg, mvp1_1_cfg, hm, out_dir)

    print("=== Group A: Projection Count Convergence (fixed L=128 vs Ref M=256, L=512) ===")
    print(
        res["projection_convergence"][
            ["scenario", "M", "L", "sw2_mean", "rel_frobenius_err", "spearman_vs_ref", "top10_jaccard_vs_ref", "top30_jaccard_vs_ref", "max_cdf_error", "elapsed_sec"]
        ].to_string(index=False)
    )
    print("\n=== Group B: Quantile Grid Convergence (fixed M=64 vs Ref M=256, L=512) ===")
    print(
        res["quantile_convergence"][
            ["scenario", "M", "L", "sw2_mean", "rel_frobenius_err", "spearman_vs_ref", "top10_jaccard_vs_ref", "top30_jaccard_vs_ref", "max_cdf_error", "elapsed_sec"]
        ].to_string(index=False)
    )
    print("\n=== Extreme Tail CDF Inversion Errors (u = 0.01, 0.05, 0.95, 0.99) ===")
    print(res["tail_inversion"].to_string(index=False))
    print("\n=== Float32 Embedding Storage Distortion ===")
    print(res["float32_error"].to_string(index=False))
    print("\n=== Posterior Consistency vs MVP-1.1 ===")
    print(res["posterior_consistency"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
