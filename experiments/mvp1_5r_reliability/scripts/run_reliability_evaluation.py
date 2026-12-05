"""Phase 4: Full Reliability Evaluation Runner for DCLF-MVP-1.5R (Section 9 Phase 4).

Uses:
  - Repaired checkpoints (13 affected) + untouched MVP-1.5 checkpoints (227 unaffected)
  - Fixed Calibration-only deployment temperatures from Phase 3 (ZERO Test / Oracle leakage)
  - High-precision Streaming Analytic Posterior Oracle (Higher: M=1024, L=4096)
  - Fixed identical test datasets verified by Phase 0 SHA256 fingerprints

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/run_reliability_evaluation.py --phase formal
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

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
from experiments.mvp1_5r_reliability.src.reliability_evaluation import (
    evaluate_reliability_for_seed,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="DCLF-MVP-1.5R Phase 4: Full Reliability Evaluation")
    parser.add_argument("--phase", choices=["smoke", "formal"], default="formal")
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    r_cfg, m15_cfg, m11_cfg = load_mvp1_5r_configs()
    mvp1_5_out = REPO_ROOT / r_cfg["experiment"]["mvp1_5_output_dir"]
    out_dir = REPO_ROOT / r_cfg["experiment"]["output_dir"]
    cal_dir = out_dir / "calibration"
    ps_dir = out_dir / "per_seed"
    sum_dir = out_dir / "summaries"
    log_dir = out_dir / "logs"
    for d in (ps_dir, sum_dir, log_dir):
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
        f"mvp1_5r_phase4_{args.phase}_{sc_tag}",
        log_dir / f"phase4_eval_{args.phase}_{sc_tag}.log",
    )
    device = resolve_device(prefer_gpu=True)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    logger.info("=" * 72)
    logger.info("DCLF-MVP-1.5R Phase 4 (%s) | Device=%s (%s) | Scenarios=%s | Seeds=%s",
                args.phase.upper(), device, gpu_name, scenarios, seeds)
    logger.info("=" * 72)

    hm = build_calibrated_history_model(m11_cfg["data"])

    for sc in scenarios:
        for seed in seeds:
            done_marker = ps_dir / f"{prefix}{sc}_seed{seed}_eval_DONE.json"
            if done_marker.exists() and not args.force:
                logger.info("[SKIP] %s seed=%d evaluation already completed", sc, seed)
                continue

            pol_json = cal_dir / f"{prefix}{sc}_seed{seed}_calibration_policies.json"
            if not pol_json.exists():
                raise FileNotFoundError(f"Missing Phase 3 calibration policy file: {pol_json}. Run Phase 3 first!")
            with open(pol_json, "r", encoding="utf-8") as f:
                cal_payload = json.load(f)

            t0 = time.perf_counter()
            splits_override = (
                {
                    "train_query": 120, "train_ref": 80,
                    "val_query": 60, "val_ref": 80,
                    "cal_query": 60, "cal_ref": 80,
                    "test_query": 48, "test_ref_banks": 2, "test_ref_size": 80,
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

            in_dim = int(bundle.feature_matrices["test_query"].shape[1])
            trained_models: Dict[str, Any] = {}
            ckpt_sources: Dict[str, str] = {}
            for m_name in METHOD_TRAINING_SPECS:
                sd, meta = load_effective_checkpoint(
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
                ckpt_sources[m_name] = meta["source_tag"]

            ev_out = evaluate_reliability_for_seed(
                bundle=bundle,
                trained_models=trained_models,
                train_scales=cal_payload["train_scales"],
                calibration_policies=cal_payload["policies"],
                mvp1_5r_cfg=r_cfg,
                mvp1_5_cfg=m15_cfg,
                device=device,
                oracle_M=128 if is_smoke else None,
                oracle_L=512 if is_smoke else None,
            )

            bank_df = pd.DataFrame(ev_out["bank_summary"])
            ent_df = pd.DataFrame(ev_out["entropy_summary"])
            pq_df = pd.DataFrame(ev_out["per_query"])

            bank_df.to_csv(ps_dir / f"{prefix}{sc}_seed{seed}_bank_summary.csv", index=False)
            ent_df.to_csv(ps_dir / f"{prefix}{sc}_seed{seed}_entropy_summary.csv", index=False)
            pq_df.to_csv(ps_dir / f"{prefix}{sc}_seed{seed}_per_query.csv", index=False)

            dt = time.perf_counter() - t0
            m100 = bank_df[bank_df["regime"] == "matched_neff_100"]
            g75 = bank_df[bank_df["regime"] == "global_matched_r75"]
            nat = bank_df[bank_df["regime"] == "natural_softmax"]
            info = {}
            for tag, sub in (("m100", m100), ("nat", nat), ("g75", g75)):
                if len(sub) > 0:
                    m3 = float(sub[sub["method"] == "M3_es_only"]["local_sw2"].mean())
                    m5 = float(sub[sub["method"] == "M5_es_vs"]["local_sw2"].mean())
                    info[tag] = {"M3": round(m3, 5), "M5": round(m5, 5), "diff": round(m5 - m3, 5)}

            with open(done_marker, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "phase": args.phase,
                        "scenario": sc,
                        "seed": seed,
                        "elapsed_sec": round(dt, 2),
                        "checkpoint_sources": ckpt_sources,
                        "quick_sw2": info,
                    },
                    f,
                    indent=2,
                )
            logger.info("[DONE] %-22s s=%d | %.1fs | %s", sc, seed, dt, info)

    # Aggregate all completed per-seed CSVs into summaries/
    b_files = sorted(ps_dir.glob(f"{prefix}*_bank_summary.csv"))
    e_files = sorted(ps_dir.glob(f"{prefix}*_entropy_summary.csv"))
    if b_files:
        all_b = pd.concat([pd.read_csv(f) for f in b_files], ignore_index=True)
        all_b.to_csv(sum_dir / f"{prefix}all_bank_summary.csv", index=False)
        per_seed = (
            all_b.groupby(["scenario", "seed", "method", "regime", "deployment_mode", "deployable"], as_index=False)
            .mean(numeric_only=True)
        )
        per_seed.to_csv(sum_dir / f"{prefix}per_seed_summary.csv", index=False)
        method_sum = (
            per_seed.groupby(["scenario", "method", "regime", "deployment_mode", "deployable"], as_index=False)
            .agg(
                n_seeds=("seed", "count"),
                local_sw2_mean=("local_sw2", "mean"),
                local_sw2_std=("local_sw2", "std"),
                local_tail_sw2_5pct_mean=("local_tail_sw2_5pct", "mean"),
                local_tail_sw2_1pct_mean=("local_tail_sw2_1pct", "mean"),
                local_vs_discrepancy_mean=("local_vs_discrepancy", "mean"),
                distance_spearman_mean=("distance_spearman", "mean"),
                recall_at_10_mean=("recall_at_10", "mean"),
                recall_at_30_mean=("recall_at_30", "mean"),
                recall_at_50_mean=("recall_at_50", "mean"),
                jaccard_at_30_mean=("jaccard_at_30", "mean"),
                obs_es_mean=("obs_es", "mean"),
                obs_vs_mean=("obs_vs", "mean"),
                obs_combined_mean=("obs_combined", "mean"),
                selected_tau_mean=("selected_tau", "mean"),
                cal_neff_mean=("cal_neff_mean", "mean"),
                cal_vs_test_neff_diff_mean=("cal_vs_test_neff_diff", "mean"),
                neff_mean=("neff_mean", "mean"),
                neff_median=("neff_median", "mean"),
                neff_q10=("neff_q10", "mean"),
                neff_q90=("neff_q90", "mean"),
                max_single_weight_mean=("max_single_weight_mean", "mean"),
                top10_weight_sum_mean=("top10_weight_sum_mean", "mean"),
                weight_entropy_mean=("weight_entropy_mean", "mean"),
            )
        )
        method_sum.to_csv(sum_dir / f"{prefix}method_summary.csv", index=False)
    if e_files:
        all_e = pd.concat([pd.read_csv(f) for f in e_files], ignore_index=True)
        all_e.to_csv(sum_dir / f"{prefix}all_entropy_summary.csv", index=False)
        ent_sum = (
            all_e.groupby(["scenario", "method", "regime", "entropy_group"], as_index=False)
            .mean(numeric_only=True)
        )
        ent_sum.to_csv(sum_dir / f"{prefix}entropy_summary.csv", index=False)

    logger.info("Phase 4 (%s) COMPLETE | aggregated %d bank files", args.phase.upper(), len(b_files))


if __name__ == "__main__":
    main()
