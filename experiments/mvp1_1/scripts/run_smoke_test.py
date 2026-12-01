#!/usr/bin/env python3
"""Phase 3 isolated end-to-end smoke test for DCLF-MVP1.1.

Runs 1 seed x 4 scenarios x 6 methods with reduced sample sizes into an isolated
temporary directory (cleaned up or kept separate from formal outputs/), verifying:
    1. All 4 data generators & pilot calibration succeed.
    2. Exact Posterior Oracle succeeds with zero NaN/Inf.
    3. All 6 methods run end-to-end.
    4. All distribution structure metrics are finite and valid.
    5. All 12 PNG+PDF figures generate successfully.
    6. Automated Markdown report generation succeeds.
"""

from __future__ import annotations

import copy
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.experiment_runner import (
    load_mvp1_1_config,
    run_all_mvp1_1_experiments,
)
from experiments.mvp1_1.scripts.analyze_results import (
    compute_all_summaries,
    generate_all_12_figures,
)
from experiments.mvp1_1.scripts.generate_report import build_report_markdown


def main() -> int:
    t0 = time.perf_counter()
    base_cfg = load_mvp1_1_config(REPO_ROOT / "experiments/mvp1_1/config/mvp1_1.yaml")
    smoke_cfg = copy.deepcopy(base_cfg)
    smoke_cfg["training"]["seeds"] = [2036]
    smoke_cfg["training"]["max_epochs"] = 12
    smoke_cfg["training"]["patience"] = 8
    smoke_cfg["evaluation"]["oracle_projection_count"] = 8
    smoke_cfg["evaluation"]["oracle_distance_samples"] = 32
    smoke_cfg["evaluation"]["posterior_eval_projections"] = 16
    smoke_cfg["evaluation"]["posterior_eval_samples"] = 64
    smoke_cfg["evaluation"]["bootstrap_resamples"] = 200
    smoke_cfg["ablations"]["hard_topk_values"] = [10]
    smoke_cfg["ablations"]["mc_convergence_queries"] = 20
    smoke_cfg["ablations"]["mc_convergence_projections"] = [8, 16]
    smoke_cfg["ablations"]["mc_convergence_samples"] = [32, 64]
    smoke_cfg["ablations"]["mc_convergence_seeds"] = [20261201, 20261202]

    smoke_sizes = {
        "metric_train": 100,
        "reference": 80,
        "validation": 50,
        "test": 60,
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix="mvp1_1_smoke_"))
    try:
        out_dir = tmp_dir / "outputs"
        rep_dir = tmp_dir / "reports"
        rep_dir.mkdir(parents=True, exist_ok=True)

        manifest = run_all_mvp1_1_experiments(
            cfg=smoke_cfg,
            repo_root=REPO_ROOT,
            seeds=[2036],
            force=True,
            out_dir_override=out_dir,
            sizes_override=smoke_sizes,
            run_ablations=True,
        )
        assert manifest["is_complete"], f"Smoke run incomplete: {manifest['failed_tasks']}"

        # Verify zero NaN / Inf in raw results
        per_seed = pd.read_csv(out_dir / "raw" / "per_seed_results.csv")
        assert len(per_seed) == 4 * 6, f"Expected 24 rows (4 scenarios x 6 methods), got {len(per_seed)}"
        num_cols = per_seed.select_dtypes(include=[np.number]).columns
        assert np.all(np.isfinite(per_seed[num_cols].values)), "Found NaN or Inf in per_seed_results.csv!"

        # Analysis & 12 figures
        tables = compute_all_summaries(smoke_cfg, out_dir, skip_hierarchical=True)
        figs = generate_all_12_figures(smoke_cfg, out_dir, tables)
        assert len(figs) == 24, f"Expected 24 figure files (12 PNG + 12 PDF), got {len(figs)}"

        # Automated report generation check
        full_md, core_md = build_report_markdown(
            smoke_cfg,
            manifest,
            tables["main_summary"],
            tables["paired_tests"],
            tables["structure_summary"],
            tables["weights_summary"],
            tables["neff_summary"],
            tables["failure_summary"],
            pd.read_csv(out_dir / "summary" / "hard_topk_summary.csv"),
            pd.read_csv(out_dir / "summary" / "mc_convergence_summary.csv"),
        )
        (rep_dir / "MVP1_1_实验报告.md").write_text(full_md, encoding="utf-8")
        (rep_dir / "MVP1_1_核心结论.md").write_text(core_md, encoding="utf-8")
        assert len(full_md) > 1000 and len(core_md) > 300

        print(f"=== DCLF-MVP1.1 Smoke Test PASSED in {time.perf_counter() - t0:.2f}s (24 figures + reports verified) ===")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
