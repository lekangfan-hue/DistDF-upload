"""Phase 1: Checkpoint Repair Runner for DCLF-MVP-1.5R (Section 3 & Section 9 Phase 1).

Retrains ONLY the 13 affected MVP-1.5 models detected dynamically from `all_train_summary.csv`
using the fixed initial-checkpoint baseline preservation logic (`checkpoint_repair.py`).
NEVER modifies or overwrites any historical MVP-1.5 checkpoint!

Usage:
    python experiments/mvp1_5r_reliability/scripts/repair_checkpoints.py --dry-run
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/repair_checkpoints.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.data_generators import build_calibrated_history_model
from experiments.mvp1_4_finite_sample.src.utils.reproducibility import resolve_device, setup_logger
from experiments.mvp1_5_single_trajectory.src.data import generate_mvp1_5_dataset
from experiments.mvp1_5_single_trajectory.src.score_losses import (
    build_single_traj_score_tensors,
    fit_train_score_baseline_scales,
)
from experiments.mvp1_5_single_trajectory.src.trainer import METHOD_TRAINING_SPECS
from experiments.mvp1_5r_reliability.src.audit import (
    audit_module_anti_leakage,
    compute_dataset_fingerprints,
    detect_affected_checkpoints,
    load_mvp1_5r_configs,
)
from experiments.mvp1_5r_reliability.src.checkpoint_repair import (
    train_single_trajectory_metric_repaired,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="DCLF-MVP-1.5R Phase 1: Repair 13 Affected Checkpoints")
    parser.add_argument("--dry-run", action="store_true", help="List the exact 13 affected checkpoints and exit without training.")
    parser.add_argument("--force", action="store_true", help="Re-run even if repaired checkpoint already exists.")
    args = parser.parse_args()

    r_cfg, m15_cfg, m11_cfg = load_mvp1_5r_configs()
    mvp1_5_out = REPO_ROOT / r_cfg["experiment"]["mvp1_5_output_dir"]
    out_dir = REPO_ROOT / r_cfg["experiment"]["output_dir"]
    rep_dir = out_dir / "repaired_checkpoints"
    sum_dir = out_dir / "summaries"
    log_dir = out_dir / "logs"
    for d in (rep_dir, sum_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("mvp1_5r_phase1_repair", log_dir / "phase1_checkpoint_repair.log")

    # Anti-leakage gate before any training
    src_dir = REPO_ROOT / "experiments" / "mvp1_5r_reliability" / "src"
    leak = audit_module_anti_leakage([src_dir / "checkpoint_repair.py"])
    if not leak["passed"]:
        raise RuntimeError(f"Anti-leakage check failed: {leak['violations']}")

    affected = detect_affected_checkpoints(mvp1_5_out, r_cfg)
    if not affected["exact_match_with_spec"]:
        raise RuntimeError(
            f"Detected affected checkpoints ({affected['affected_count']}) do not match Section 1.4 specification!"
        )
    records = affected["affected_records"]

    logger.info("=" * 72)
    logger.info("DCLF-MVP-1.5R Phase 1: Checkpoint Repair | count=%d | dry_run=%s", len(records), args.dry_run)
    logger.info("=" * 72)
    for i, r in enumerate(records, 1):
        logger.info(
            "  [%02d/%02d] %-24s | seed=%d | %-18s | old_epoch=%d | init=%.6f -> old_best=%.6f",
            i,
            len(records),
            r["scenario"],
            int(r["seed"]),
            r["method"],
            int(r["best_epoch"]),
            float(r["diag_init_val_loss"]),
            float(r["best_val_loss"]),
        )

    if args.dry_run:
        logger.info("[DRY-RUN] Verified exact 13 affected models. No weights modified or trained.")
        return

    device = resolve_device(prefer_gpu=True)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    logger.info("Running checkpoint repair on Device=%s (%s)", device, gpu_name)

    hm = build_calibrated_history_model(m11_cfg["data"])
    imp_eps = float(r_cfg["checkpoint_repair"]["improvement_eps"])

    # Cache datasets & train_scales per (scenario, seed) so shared seeds (e.g. D/2047) are generated once
    bundle_cache: Dict[tuple, Any] = {}
    scales_cache: Dict[tuple, Dict[str, float]] = {}
    fp_cache: Dict[tuple, Dict[str, Any]] = {}

    summary_rows: List[Dict[str, Any]] = []
    curve_rows: List[Dict[str, Any]] = []

    for i, r in enumerate(records, 1):
        sc = str(r["scenario"])
        seed = int(r["seed"])
        m_name = str(r["method"])
        out_ckpt = rep_dir / f"{sc}_seed{seed}_{m_name}_repaired.pt"
        orig_ckpt_path = mvp1_5_out / "checkpoints" / f"{sc}_seed{seed}_{m_name}.pt"

        key = (sc, seed)
        if key not in bundle_cache:
            bundle = generate_mvp1_5_dataset(
                scenario_name=sc,
                seed=seed,
                mvp1_1_cfg=m11_cfg,
                mvp1_5_cfg=m15_cfg,
                history_model=hm,
            )
            bundle_cache[key] = bundle
            fp_cache[key] = compute_dataset_fingerprints(bundle)
            tv_tmp = bundle.training_view()
            tr_t = build_single_traj_score_tensors(
                tv_tmp.Y_train,
                tv_tmp.Y_train_ref,
                tv_tmp.H,
                tv_tmp.C_Y,
                temporal_lags=m15_cfg["scoring"]["temporal_lags"],
                normalize_per_lag=bool(m15_cfg["scoring"]["normalize_per_lag"]),
                include_cross_variable=False,
                vs_p=float(m15_cfg["scoring"]["vs_p"]),
                es_beta=float(m15_cfg["scoring"]["es_beta"]),
                device=device,
            )
            scales_cache[key] = fit_train_score_baseline_scales(tr_t, eps=float(m15_cfg["scoring"]["eps"]))

        bundle = bundle_cache[key]
        train_scales = scales_cache[key]
        fp = fp_cache[key]

        if out_ckpt.exists() and not args.force:
            payload = torch.load(out_ckpt, map_location="cpu")
            logger.info(
                "  [SKIP %02d/%02d] %s seed=%d %s | outcome=%s | source=%s | epoch=%d | init=%.6f -> best=%.6f",
                i, len(records), sc, seed, m_name,
                payload["training_outcome"], payload["checkpoint_source"],
                int(payload["best_epoch"]), float(payload["init_val_loss"]), float(payload["best_val_loss"]),
            )
            summary_rows.append(payload["repair_summary"])
            for h_row in payload["history"]:
                curve_rows.append({"scenario": sc, "seed": seed, "method": m_name, **h_row})
            continue

        tv = bundle.training_view()
        m_spec = METHOD_TRAINING_SPECS[m_name]
        res = train_single_trajectory_metric_repaired(
            method_name=m_name,
            train_view=tv,
            mvp1_5_cfg=m15_cfg,
            seed=seed,
            device=device,
            improvement_eps=imp_eps,
            fixed_train_scales=train_scales if not m_spec["include_cross_var"] else None,
        )

        # Verify init_val_loss matches MVP-1.5 historical init_val_loss (data & model init reproducibility!)
        orig_init = float(r["diag_init_val_loss"])
        init_repro_abs_diff = abs(res.init_val_loss - orig_init)

        # Strict post-condition: repaired best_val_loss <= init_val_loss
        if not res.numerical_failure and res.best_val_loss > res.init_val_loss + 1e-12:
            raise RuntimeError(
                f"Post-condition violated for {sc} seed={seed} {m_name}: best={res.best_val_loss} > init={res.init_val_loss}"
            )

        repair_summary = {
            "scenario": sc,
            "seed": seed,
            "method": m_name,
            "orig_best_epoch": int(r["best_epoch"]),
            "orig_init_val_loss": orig_init,
            "orig_best_val_loss": float(r["best_val_loss"]),
            "init_val_loss": float(res.init_val_loss),
            "init_repro_abs_diff": float(init_repro_abs_diff),
            "best_epoch": int(res.best_epoch),
            "best_val_loss": float(res.best_val_loss),
            "val_loss_gain_vs_orig": float(float(r["best_val_loss"]) - res.best_val_loss),
            "checkpoint_source": res.checkpoint_source,
            "training_outcome": res.training_outcome,
            "numerical_failure": bool(res.numerical_failure),
            "failure_reasons": ";".join(res.failure_reasons),
            "s_es": float(res.s_es),
            "s_vs": float(res.s_vs),
            "num_parameters": int(res.num_parameters),
            "elapsed_sec": float(res.elapsed_sec),
            "dataset_combined_sha256": fp["combined_sha256"],
            "original_checkpoint_path": str(orig_ckpt_path.relative_to(REPO_ROOT)),
            "repaired_checkpoint_path": str(out_ckpt.relative_to(REPO_ROOT)),
            **{f"diag_{k}": float(v) for k, v in res.final_diagnostics.items()},
        }

        torch.save(
            {
                "scenario": sc,
                "seed": seed,
                "method": m_name,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "init_state_dict": res.init_state_dict,
                "state_dict": res.state_dict,
                "init_val_loss": float(res.init_val_loss),
                "best_val_loss": float(res.best_val_loss),
                "best_epoch": int(res.best_epoch),
                "checkpoint_source": res.checkpoint_source,
                "training_outcome": res.training_outcome,
                "numerical_failure": bool(res.numerical_failure),
                "failure_reasons": res.failure_reasons,
                "s_es": float(res.s_es),
                "s_vs": float(res.s_vs),
                "dataset_fingerprints": fp,
                "repair_summary": repair_summary,
                "history": res.history,
            },
            out_ckpt,
        )

        summary_rows.append(repair_summary)
        for h_row in res.history:
            curve_rows.append({"scenario": sc, "seed": seed, "method": m_name, **h_row})

        logger.info(
            "  [DONE %02d/%02d] %-22s s=%d %-17s | outcome=%-14s src=%-13s ep=%d | init=%.6f (diff=%.1e) | orig=%.6f -> new=%.6f",
            i,
            len(records),
            sc,
            seed,
            m_name,
            res.training_outcome,
            res.checkpoint_source,
            res.best_epoch,
            res.init_val_loss,
            init_repro_abs_diff,
            float(r["best_val_loss"]),
            res.best_val_loss,
        )

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(sum_dir / "phase1_checkpoint_repair_summary.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(rep_dir / "phase1_repaired_train_curves.csv", index=False)

    all_non_worse = bool((sum_df["best_val_loss"] <= sum_df["init_val_loss"] + 1e-12).all())
    n_improved = int((sum_df["training_outcome"] == "improved").sum())
    n_no_imp = int((sum_df["training_outcome"] == "no_improvement").sum())
    n_num_fail = int((sum_df["training_outcome"] == "numerical_failure").sum())
    max_init_diff = float(sum_df["init_repro_abs_diff"].max())

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_repaired": int(len(sum_df)),
        "n_improved": n_improved,
        "n_no_improvement": n_no_imp,
        "n_numerical_failure": n_num_fail,
        "all_best_le_init": all_non_worse,
        "max_init_val_loss_repro_diff": max_init_diff,
    }
    with open(sum_dir / "phase1_checkpoint_repair_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info("=" * 72)
    logger.info(
        "Phase 1 COMPLETE | repaired=%d | improved=%d | no_improvement=%d | numerical_failure=%d | all_best<=init=%s | max_init_diff=%.2e",
        len(sum_df), n_improved, n_no_imp, n_num_fail, all_non_worse, max_init_diff,
    )
    logger.info("=" * 72)


if __name__ == "__main__":
    main()
