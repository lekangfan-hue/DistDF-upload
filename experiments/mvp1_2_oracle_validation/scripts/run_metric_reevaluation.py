"""Phase 4 & 5 runner: Re-evaluate all 6 MVP-1.1 methods across 4 scenarios x 10 seeds
using the Analytic Posterior Oracle and run full statistical analysis.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_2_oracle_validation/scripts/run_metric_reevaluation.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import scipy
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.data_generators import build_calibrated_history_model
from experiments.mvp1_1.src.metric_methods import resolve_accelerator
from experiments.mvp1_2_oracle_validation.src.metric_re_evaluation import (
    aggregate_reeval_outputs,
    reevaluate_single_seed,
)
from experiments.mvp1_2_oracle_validation.src.statistical_analysis import (
    run_reevaluation_statistical_analysis,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_git(args: List[str]) -> str:
    try:
        out = subprocess.check_output(["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "UNKNOWN"


def build_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("mvp1_2_reeval")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DCLF-MVP1.2 Analytic Oracle Re-evaluation")
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/mvp1_2_oracle_validation/config/oracle_validation.yaml",
    )
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-stats", action="store_true")
    args = parser.parse_args()

    cfg_path = REPO_ROOT / args.config
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mvp1_1_cfg_path = REPO_ROOT / cfg["experiment"]["mvp1_1_config"]
    with open(mvp1_1_cfg_path, "r", encoding="utf-8") as f:
        mvp1_1_cfg = yaml.safe_load(f)

    out_dir = REPO_ROOT / cfg["experiment"]["output_dir"]
    log_path = out_dir / "logs" / "mvp1_2_reevaluation.log"
    logger = build_logger(log_path)

    device = resolve_accelerator("auto")
    if device.type == "cuda":
        if device.index is None:
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        _ = torch.zeros(1, device=device)  # Initialize CUDA caching allocator before memory stats
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "CPU"

    scenarios = args.scenarios if args.scenarios else list(cfg["oracle"]["scenarios"])
    seeds = args.seeds if args.seeds else [int(s) for s in cfg["reevaluation"]["seeds"]]

    logger.info("=" * 72)
    logger.info("DCLF-MVP1.2 Metric Re-evaluation Starting")
    logger.info("Config: %s | M=%d, L=%d", cfg_path, cfg["reevaluation"]["M"], cfg["reevaluation"]["L"])
    logger.info("Device: %s (%s) | CUDA_VISIBLE_DEVICES=%s", device, gpu_name, os.environ.get("CUDA_VISIBLE_DEVICES", "unset"))
    logger.info("Scenarios: %s | Seeds: %s", scenarios, seeds)
    logger.info("=" * 72)

    t_start = time.perf_counter()
    history_model = build_calibrated_history_model(mvp1_1_cfg["data"])

    run_metas: List[Dict[str, Any]] = []
    for sc in scenarios:
        for seed in seeds:
            meta = reevaluate_single_seed(
                scenario=sc,
                seed=seed,
                cfg=cfg,
                mvp1_1_cfg=mvp1_1_cfg,
                history_model=history_model,
                repo_root=REPO_ROOT,
                out_dir=out_dir,
                device=device,
                logger=logger,
                force=args.force,
            )
            run_metas.append(meta)

    aggregate_reeval_outputs(out_dir)
    logger.info("Aggregated reeval_per_seed.csv, reeval_per_query.csv, reeval_neff_control.csv")

    if not args.skip_stats:
        t_stat = time.perf_counter()
        logger.info("Running Phase 5 statistical analysis (paired bootstrap, Holm, hierarchical bootstrap)...")
        stats = run_reevaluation_statistical_analysis(cfg, REPO_ROOT, out_dir)
        logger.info(
            "Statistical analysis completed in %.1fs (%d summary rows, %d paired test rows)",
            time.perf_counter() - t_stat,
            len(stats["summary"]),
            len(stats["paired_tests"]),
        )

    total_sec = time.perf_counter() - t_start
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    # Collect SHA256 of all MVP-1.2 source & script files for full provenance
    mvp1_2_root = REPO_ROOT / "experiments" / "mvp1_2_oracle_validation"
    source_hashes: Dict[str, str] = {}
    for sub in ("src", "scripts", "config"):
        for p in sorted((mvp1_2_root / sub).glob("*")):
            if p.is_file():
                source_hashes[str(p.relative_to(REPO_ROOT))] = sha256_file(p)

    manifest = {
        "experiment": cfg["experiment"]["name"],
        "description": cfg["experiment"]["description"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": run_git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_commit": run_git(["rev-parse", "HEAD"]),
        "git_dirty": bool(run_git(["status", "--porcelain"])),
        "config_path": str(cfg_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(cfg_path),
        "mvp1_1_config_sha256": sha256_file(mvp1_1_cfg_path),
        "source_sha256": source_hashes,
        "oracle_settings": {
            "precision": cfg["oracle"]["precision"],
            "M": int(cfg["reevaluation"]["M"]),
            "L": int(cfg["reevaluation"]["L"]),
            "projection_seed": int(cfg["oracle"]["random_seed"]),
            "bisection_iterations": int(cfg["oracle"]["bisection_iterations"]),
            "cdf_tolerance": float(cfg["oracle"]["cdf_tolerance"]),
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": str(device),
            "gpu_name": gpu_name,
            "total_elapsed_sec": round(total_sec, 2),
            "peak_rss_mb": round(peak_rss_mb, 1),
            "peak_gpu_allocated_mb": round(peak_gpu_mb, 2),
        },
        "completion": {
            "n_scenarios": len(scenarios),
            "n_seeds": len(seeds),
            "n_expected_runs": len(scenarios) * len(seeds),
            "n_completed_runs": len(run_metas),
            "max_cdf_error_across_all_runs": float(max(m["max_cdf_error"] for m in run_metas)) if run_metas else None,
        },
        "config": cfg,
    }
    manifest_path = out_dir / "logs" / "mvp1_2_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Saved manifest to %s | Total time=%.1fs | Peak RSS=%.1fMB | Peak GPU=%.1fMB",
                manifest_path, total_sec, peak_rss_mb, peak_gpu_mb)


if __name__ == "__main__":
    main()
