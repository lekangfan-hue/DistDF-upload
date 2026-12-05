"""Phase 0: Baseline Audit Script for DCLF-MVP-1.5R (Section 1 & Section 9 Phase 0).

Audits and locks MVP-1.5 historical provenance WITHOUT modifying any historical file:
  1. Dynamic detection of affected checkpoints (verifies exact match with Section 1.4's 13 runs).
  2. SHA256 dataset reproducibility fingerprints for all 4 scenarios x 10 seeds (all splits + 3 banks).
  3. Integrity verification of all 240 original MVP-1.5 model weight checkpoints.
  4. Oracle configuration & MVP-1.5 convergence audit snapshot.
  5. Bootstrap index structure audit confirming crossed (Query x Reference Bank) sharing.
  6. Static AST anti-leakage audit on MVP-1.5R training & calibration modules.

Usage:
    python experiments/mvp1_5r_reliability/scripts/audit_baseline.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.data_generators import build_calibrated_history_model
from experiments.mvp1_4_finite_sample.src.utils.reproducibility import setup_logger
from experiments.mvp1_5_single_trajectory.src.data import generate_mvp1_5_dataset
from experiments.mvp1_5r_reliability.src.audit import (
    audit_bootstrap_index_structure,
    audit_existing_checkpoints,
    audit_module_anti_leakage,
    compute_dataset_fingerprints,
    detect_affected_checkpoints,
    load_mvp1_5r_configs,
)


def main() -> None:
    t0 = time.perf_counter()
    r_cfg, m15_cfg, m11_cfg = load_mvp1_5r_configs()

    mvp1_5_out = REPO_ROOT / r_cfg["experiment"]["mvp1_5_output_dir"]
    out_dir = REPO_ROOT / r_cfg["experiment"]["output_dir"]
    sum_dir = out_dir / "summaries"
    log_dir = out_dir / "logs"
    sum_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("mvp1_5r_phase0_audit", log_dir / "phase0_baseline_audit.log")
    logger.info("=" * 72)
    logger.info("DCLF-MVP-1.5R Phase 0: Baseline Audit")
    logger.info("=" * 72)

    # 1. Affected checkpoint dynamic detection
    affected = detect_affected_checkpoints(mvp1_5_out, r_cfg)
    logger.info(
        "[1/6] Affected checkpoints: %d / %d (exact match with Section 1.4=%s, all epoch 1=%s; borderline sub-1e-4=%d)",
        affected["affected_count"],
        affected["total_training_runs"],
        affected["exact_match_with_spec"],
        affected["all_affected_selected_epoch_1"],
        affected["borderline_sub_1e4_count"],
    )
    pd.DataFrame(affected["affected_records"]).to_csv(sum_dir / "phase0_affected_checkpoints.csv", index=False)

    # 2. Original checkpoint integrity verification (240 .pt files)
    ckpt_inv = audit_existing_checkpoints(mvp1_5_out, r_cfg)
    logger.info(
        "[2/6] Original checkpoint inventory: checked=%d/%d, missing=%d, nonfinite=%d, params=%s, passed=%s",
        ckpt_inv["checked_ok"],
        ckpt_inv["expected_total"],
        ckpt_inv["missing_count"],
        ckpt_inv["nonfinite_count"],
        ckpt_inv["unique_param_counts"],
        ckpt_inv["passed"],
    )

    # 3. Dataset SHA256 reproducibility fingerprints across all 4 scenarios x 10 seeds
    hm = build_calibrated_history_model(m11_cfg["data"])
    fp_rows = []
    fp_full = {}
    all_zero_overlap = True
    for sc in r_cfg["experiment"]["scenarios"]:
        for seed in r_cfg["experiment"]["seeds"]:
            bundle = generate_mvp1_5_dataset(
                scenario_name=sc,
                seed=int(seed),
                mvp1_1_cfg=m11_cfg,
                mvp1_5_cfg=m15_cfg,
                history_model=hm,
            )
            fp = compute_dataset_fingerprints(bundle)
            all_zero_overlap = all_zero_overlap and fp["zero_episode_overlap"]
            fp_full[f"{sc}_seed{seed}"] = fp
            fp_rows.append(
                {
                    "scenario": sc,
                    "seed": int(seed),
                    "combined_sha256": fp["combined_sha256"],
                    "zero_episode_overlap": fp["zero_episode_overlap"],
                    "total_episodes": fp["total_episodes"],
                    "X_train_sha256": fp["split_fingerprints"]["train_query_X_feat"][:16],
                    "Y_train_sha256": fp["split_fingerprints"]["train_query_futures"][:16],
                    "test_query_sha256": fp["split_fingerprints"]["test_query_histories"][:16],
                }
            )
    pd.DataFrame(fp_rows).to_csv(sum_dir / "phase0_dataset_fingerprints.csv", index=False)
    with open(sum_dir / "phase0_dataset_fingerprints_full.json", "w", encoding="utf-8") as f:
        json.dump(fp_full, f, indent=2)
    logger.info(
        "[3/6] Dataset SHA256 fingerprints generated for %d (scenario, seed) bundles | all_zero_overlap=%s",
        len(fp_rows),
        all_zero_overlap,
    )

    # 4. Oracle configuration & historical MVP-1.5 convergence snapshot
    mvp1_5_orc_csv = mvp1_5_out / "summaries" / "oracle_convergence_audit.csv"
    orc_hist_df = pd.read_csv(mvp1_5_orc_csv)
    orig_256_1024 = orc_hist_df[(orc_hist_df["M"] == 256) & (orc_hist_df["L"] == 1024) & (orc_hist_df["sweep_type"] == "projection_M_at_L1024")]
    oracle_snapshot = {
        "mvp1_5_config": m15_cfg["oracle"],
        "mvp1_5r_target_config": r_cfg["oracle"],
        "mvp1_5_sw2_rel_err_at_256_1024_vs_512_2048": {
            str(r["scenario"]): float(r["sw2_rel_err"]) for _, r in orig_256_1024.iterrows()
        },
    }
    logger.info(
        "[4/6] Historical Oracle SW2 rel error (256,1024 vs 512,2048): %s",
        {k: f"{100*v:.2f}%" for k, v in oracle_snapshot["mvp1_5_sw2_rel_err_at_256_1024_vs_512_2048"].items()},
    )

    # 5. Bootstrap index structure check
    boot_audit = audit_bootstrap_index_structure(mvp1_5_out)
    logger.info("[5/6] Bootstrap structure audit: %s", boot_audit["diagnosis"])

    # 6. Static anti-leakage audit
    src_dir = REPO_ROOT / "experiments" / "mvp1_5r_reliability" / "src"
    leak_audit = audit_module_anti_leakage([src_dir / "checkpoint_repair.py", src_dir / "ess_calibration.py"])
    logger.info("[6/6] Static AST anti-leakage audit: passed=%s (violations=%s)", leak_audit["passed"], leak_audit["violations"])

    # Historical baseline summary snapshot (read-only lock)
    with open(mvp1_5_out / "summaries" / "hypothesis_verdict.json", "r", encoding="utf-8") as f:
        hist_verdict = json.load(f)

    overall_passed = bool(
        affected["exact_match_with_spec"]
        and affected["all_affected_selected_epoch_1"]
        and ckpt_inv["passed"]
        and all_zero_overlap
        and boot_audit["queries_shared_across_banks"]
        and boot_audit["old_bootstrap_independently_sampled_queries_per_bank"]
        and leak_audit["passed"]
    )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "overall_audit_passed": overall_passed,
        "affected_checkpoints": affected,
        "original_checkpoint_inventory": ckpt_inv,
        "dataset_fingerprints_summary": {
            "n_bundles": len(fp_rows),
            "all_zero_episode_overlap": all_zero_overlap,
        },
        "oracle_snapshot": oracle_snapshot,
        "bootstrap_structure_audit": boot_audit,
        "anti_leakage_audit": leak_audit,
        "mvp1_5_historical_verdict": hist_verdict,
    }
    out_json = sum_dir / "phase0_baseline_audit.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info("=" * 72)
    logger.info("Phase 0 Audit COMPLETE | overall_audit_passed=%s | saved to %s", overall_passed, out_json)
    logger.info("=" * 72)
    if not overall_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
