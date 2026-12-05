"""Phase 2: High-Precision Streaming Oracle Convergence Audit & Full Test Re-Evaluation (Section 4 & 9).

Executes two strict sub-stages (both resumable):
  Stage 2A: Small-scale high-precision convergence audit up to M=2048, L=8192 across 4 scenarios
            and 3 independent projection seeds [20261201, 20261202, 20261203] with nested V_M subset V_{2M}
            and explicit Scenario D tail-vs-core quantile error.
  Stage 2B: Full test-set re-evaluation on fixed model weights (repaired + untouched MVP-1.5) for
            M0_euclidean, M2_concat_euclidean, M3_es_only, M4_vs_only, M5_es_vs, M7_uniform across
            Original(256,1024), High(512,2048), Higher(1024,4096) x 3 projection seeds + pooled projection.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/run_oracle_precision.py --phase smoke
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/run_oracle_precision.py --phase formal
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.data_generators import build_calibrated_history_model
from experiments.mvp1_4_finite_sample.src.utils.reproducibility import resolve_device, setup_logger
from experiments.mvp1_5_single_trajectory.src.data import generate_mvp1_5_dataset
from experiments.mvp1_5_single_trajectory.src.metric_model import create_mvp1_5_metric_net
from experiments.mvp1_5_single_trajectory.src.trainer import METHOD_TRAINING_SPECS
from experiments.mvp1_5r_reliability.src.audit import load_mvp1_5r_configs
from experiments.mvp1_5r_reliability.src.checkpoint_repair import load_effective_checkpoint
from experiments.mvp1_5r_reliability.src.oracle_precision import (
    evaluate_oracle_precision_for_seed,
    run_small_scale_high_precision_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="DCLF-MVP-1.5R Phase 2: High-Precision Oracle Audit")
    parser.add_argument("--phase", choices=["smoke", "formal"], default="formal")
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--skip-small-scale", action="store_true")
    parser.add_argument("--skip-full-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    r_cfg, m15_cfg, m11_cfg = load_mvp1_5r_configs()
    mvp1_5_out = REPO_ROOT / r_cfg["experiment"]["mvp1_5_output_dir"]
    out_dir = REPO_ROOT / r_cfg["experiment"]["output_dir"]
    orc_dir = out_dir / "oracle_precision"
    sum_dir = out_dir / "summaries"
    log_dir = out_dir / "logs"
    for d in (orc_dir, sum_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    is_smoke = args.phase == "smoke"
    prefix = "smoke_" if is_smoke else ""
    scenarios = (
        args.scenarios
        if args.scenarios
        else (list(r_cfg["smoke"]["scenarios"]) if is_smoke else list(r_cfg["experiment"]["scenarios"]))
    )
    seeds = (
        [int(s) for s in args.seeds]
        if args.seeds
        else ([int(r_cfg["smoke"]["data_seed"])] if is_smoke else [int(s) for s in r_cfg["experiment"]["seeds"]])
    )

    sc_tag = "_".join(scenarios)
    logger = setup_logger(
        f"mvp1_5r_phase2_{args.phase}_{sc_tag}",
        log_dir / f"phase2_oracle_{args.phase}_{sc_tag}.log",
    )
    device = resolve_device(prefer_gpu=True)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    logger.info("=" * 72)
    logger.info(
        "DCLF-MVP-1.5R Phase 2 (%s) | Device=%s (%s) | Scenarios=%s | Seeds=%s",
        args.phase.upper(), device, gpu_name, scenarios, seeds,
    )
    logger.info("=" * 72)

    hm = build_calibrated_history_model(m11_cfg["data"])
    orc_cfg = r_cfg["oracle"]
    p_seeds = (
        [int(x) for x in r_cfg["smoke"]["projection_seeds"]]
        if is_smoke
        else [int(x) for x in orc_cfg["projection_seeds"]]
    )

    # =========================================================================
    # Stage 2A: Small-scale high-precision convergence audit (up to M=2048, L=8192)
    # =========================================================================
    if not args.skip_small_scale:
        ss_cfg = orc_cfg["small_scale_audit"]
        n_q_ss = int(r_cfg["smoke"]["n_query"] if is_smoke else ss_cfg["n_query"])
        n_r_ss = int(r_cfg["smoke"]["n_ref"] if is_smoke else ss_cfg["n_ref"])
        m_grid = r_cfg["smoke"]["M_grid"] if is_smoke else ss_cfg["M_grid"]
        l_grid = r_cfg["smoke"]["L_grid"] if is_smoke else ss_cfg["L_grid"]
        ref_M = int(r_cfg["smoke"]["ref_M"] if is_smoke else ss_cfg["ref_M"])
        ref_L = int(r_cfg["smoke"]["ref_L"] if is_smoke else ss_cfg["ref_L"])
        data_seed = int(ss_cfg["data_seed"])

        for sc in scenarios:
            ss_out = orc_dir / f"{prefix}small_scale_{sc}.csv"
            if ss_out.exists() and not args.force:
                logger.info("[SKIP 2A] %s small-scale audit already exists", sc)
                continue
            t0 = time.perf_counter()
            bundle = generate_mvp1_5_dataset(
                scenario_name=sc,
                seed=data_seed,
                mvp1_1_cfg=m11_cfg,
                mvp1_5_cfg=m15_cfg,
                history_model=hm,
            )
            X_q = bundle.splits["test_query"].histories[:n_q_ss]
            X_r = bundle.test_ref_banks[0].histories[:n_r_ss]
            df_ss = run_small_scale_high_precision_audit(
                generator=bundle.generator,
                X_q=X_q,
                X_r=X_r,
                M_grid=m_grid,
                L_grid=l_grid,
                ref_M=ref_M,
                ref_L=ref_L,
                projection_seeds=p_seeds,
                device=device,
            )
            df_ss.to_csv(ss_out, index=False)
            dt = time.perf_counter() - t0
            pooled_orig = df_ss[
                (df_ss["projection_seed"] == "pooled_sq_mean")
                & (df_ss["M"] == m_grid[0])
                & (df_ss["L"] == l_grid[0])
            ]
            err_msg = f"{100.0 * float(pooled_orig['sw2_rel_err'].iloc[0]):.2f}%" if len(pooled_orig) > 0 else "n/a"
            logger.info("[DONE 2A] %s | %.1fs | ref=(%d,%d) | pooled SW2 rel err @(%d,%d)=%s",
                        sc, dt, ref_M, ref_L, m_grid[0], l_grid[0], err_msg)

        # Merge all small-scale CSVs if all 4 scenarios exist
        ss_files = sorted(orc_dir.glob(f"{prefix}small_scale_*.csv"))
        if ss_files:
            all_ss = pd.concat([pd.read_csv(f) for f in ss_files], ignore_index=True)
            all_ss.to_csv(sum_dir / f"{prefix}oracle_small_scale_convergence.csv", index=False)

    # =========================================================================
    # Stage 2B: Full Test-Set Precision Re-Evaluation (Original / High / Higher x 3 proj seeds)
    # =========================================================================
    if not args.skip_full_test:
        levels_cfg = r_cfg["smoke"]["levels"] if is_smoke else orc_cfg["levels"]
        focus_methods = list(orc_cfg["focus_methods"])
        matched_targets = [15, 40] if is_smoke else [int(x) for x in r_cfg["evaluation"]["matched_neff"]]
        top_ks = [int(k) for k in orc_cfg["top_k"]]
        dist_eps = float(m15_cfg["model"].get("dist_norm_eps", 1.0e-8))
        neff_tol = float(r_cfg["evaluation"]["neff_tolerance"])

        for sc in scenarios:
            for seed in seeds:
                done_marker = orc_dir / f"{prefix}{sc}_seed{seed}_oracle_DONE.json"
                if done_marker.exists() and not args.force:
                    logger.info("[SKIP 2B] %s seed=%d already completed", sc, seed)
                    continue

                t0 = time.perf_counter()
                splits_override = (
                    {
                        "train_query": 120,
                        "train_ref": 80,
                        "val_query": 60,
                        "val_ref": 80,
                        "cal_query": 60,
                        "cal_ref": 80,
                        "test_query": 48,
                        "test_ref_banks": 2,
                        "test_ref_size": 80,
                    }
                    if is_smoke
                    else None
                )
                bundle = generate_mvp1_5_dataset(
                    scenario_name=sc,
                    seed=seed,
                    mvp1_1_cfg=m11_cfg,
                    mvp1_5_cfg=m15_cfg,
                    history_model=hm,
                    splits_override=splits_override,
                )

                # Load fixed effective checkpoints (repaired for the 13 affected, untouched for the rest)
                trained_models: Dict[str, Any] = {}
                in_dim = int(bundle.feature_matrices["test_query"].shape[1])
                for m_name in focus_methods:
                    if m_name in METHOD_TRAINING_SPECS:
                        sd, _ = load_effective_checkpoint(
                            scenario=sc,
                            seed=seed,
                            method=m_name,
                            mvp1_5_out_dir=mvp1_5_out,
                            mvp1_5r_out_dir=out_dir,
                            use_repaired=True,
                        )
                        net = create_mvp1_5_metric_net(m15_cfg["model"], input_dim=in_dim).to(device)
                        net.load_state_dict({k: v.to(device) for k, v in sd.items()})
                        net.eval()
                        trained_models[m_name] = net

                bank_df, pq_df = evaluate_oracle_precision_for_seed(
                    bundle=bundle,
                    trained_models=trained_models,
                    levels_cfg=levels_cfg,
                    projection_seeds=p_seeds,
                    focus_methods=focus_methods,
                    matched_neff_targets=matched_targets,
                    top_ks=top_ks,
                    dist_eps=dist_eps,
                    neff_tol=neff_tol,
                    device=device,
                )
                bank_df.to_csv(orc_dir / f"{prefix}{sc}_seed{seed}_bank_precision.csv", index=False)
                pq_df.to_csv(orc_dir / f"{prefix}{sc}_seed{seed}_per_query_precision.csv", index=False)

                dt = time.perf_counter() - t0
                # Log M5 vs M3 diff across levels for pooled projections at first matched target
                m_reg = f"matched_neff_{matched_targets[0]}"
                summary_log = {}
                for lv_name in levels_cfg:
                    sub = bank_df[
                        (bank_df["level"] == lv_name)
                        & (bank_df["projection_seed"] == "pooled_sq_mean")
                        & (bank_df["regime"] == m_reg)
                    ]
                    if len(sub) > 0:
                        m5 = float(sub[sub["method"] == "M5_es_vs"]["local_sw2"].mean())
                        m3 = float(sub[sub["method"] == "M3_es_only"]["local_sw2"].mean())
                        summary_log[lv_name] = round(m5 - m3, 6)

                with open(done_marker, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "phase": args.phase,
                            "scenario": sc,
                            "seed": seed,
                            "elapsed_sec": round(dt, 2),
                            "m5_minus_m3_pooled": summary_log,
                        },
                        f,
                        indent=2,
                    )
                logger.info("[DONE 2B] %s s=%d | %.1fs | pooled dSW2(M5-M3)@%s = %s", sc, seed, dt, m_reg, summary_log)

        # Aggregate all completed precision CSVs into summaries/
        bank_files = sorted(orc_dir.glob(f"{prefix}*_bank_precision.csv"))
        if bank_files:
            all_b = pd.concat([pd.read_csv(f) for f in bank_files], ignore_index=True)
            all_b.to_csv(sum_dir / f"{prefix}oracle_precision_all_banks.csv", index=False)
            agg = (
                all_b.groupby(["scenario", "level", "M", "L", "projection_seed", "method", "regime"], as_index=False)
                .agg(
                    local_sw2_mean=("local_sw2", "mean"),
                    local_sw2_std=("local_sw2", "std"),
                    local_tail_sw2_5pct_mean=("local_tail_sw2_5pct", "mean"),
                    local_tail_sw2_1pct_mean=("local_tail_sw2_1pct", "mean"),
                    distance_spearman_mean=("distance_spearman", "mean"),
                    recall_at_10_mean=("recall_at_10", "mean"),
                    recall_at_30_mean=("recall_at_30", "mean"),
                    recall_at_50_mean=("recall_at_50", "mean"),
                    jaccard_at_30_mean=("jaccard_at_30", "mean"),
                )
            )
            agg.to_csv(sum_dir / f"{prefix}oracle_precision_summary.csv", index=False)


if __name__ == "__main__":
    main()
