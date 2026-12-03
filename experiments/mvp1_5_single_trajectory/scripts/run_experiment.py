"""Phase 1 (Pilot: seeds 2046-2048) & Phase 2 (Formal: seeds 2046-2055) Experiment Runner.

Features:
  - Resumable per-(scenario, seed) execution with immediate persistence of checkpoints,
    training curves, stability diagnostics, bank summaries, entropy summaries, and per-query CSVs.
  - Strictly enforces Leakage Audit before any training begins.
  - Never aborts other seeds if one seed encounters a training anomaly; flags and logs all failures.
  - Supports --scenarios and --seeds flags for clean multi-scenario GPU parallelization.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5_single_trajectory/scripts/run_experiment.py --phase pilot
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5_single_trajectory/scripts/run_experiment.py --phase formal
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.data_generators import build_calibrated_history_model
from experiments.mvp1_4_finite_sample.src.utils.reproducibility import resolve_device, setup_logger
from experiments.mvp1_5_single_trajectory.src.audit import audit_trainer_source_code
from experiments.mvp1_5_single_trajectory.src.data import generate_mvp1_5_dataset
from experiments.mvp1_5_single_trajectory.src.evaluation import evaluate_all_methods_for_seed
from experiments.mvp1_5_single_trajectory.src.metric_model import create_mvp1_5_metric_net
from experiments.mvp1_5_single_trajectory.src.score_losses import (
    build_single_traj_score_tensors,
    fit_train_score_baseline_scales,
)
from experiments.mvp1_5_single_trajectory.src.trainer import (
    METHOD_TRAINING_SPECS,
    train_single_trajectory_metric,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="DCLF-MVP-1.5 Single-Trajectory Experiment Runner")
    parser.add_argument("--phase", choices=["pilot", "formal"], default="formal")
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    mod_root = REPO_ROOT / "experiments" / "mvp1_5_single_trajectory"
    with open(mod_root / "config" / "mvp1_5.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(REPO_ROOT / cfg["experiment"]["mvp1_1_config"], "r", encoding="utf-8") as f:
        mvp1_1_cfg = yaml.safe_load(f)

    # Mandatory static leakage gate before running
    static_audit = audit_trainer_source_code()
    if not static_audit["passed"]:
        raise RuntimeError(f"Static anti-leakage check FAILED: {static_audit['violations']}")

    out_dir = REPO_ROOT / cfg["experiment"]["output_dir"]
    ckpt_dir = out_dir / "checkpoints"
    per_seed_dir = out_dir / "per_seed"
    raw_dir = out_dir / "raw"
    logs_dir = out_dir / "logs"
    for d in (ckpt_dir, per_seed_dir, raw_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    scenarios = args.scenarios if args.scenarios else list(cfg["experiment"]["scenarios"])
    if args.seeds:
        seeds = [int(s) for s in args.seeds]
    elif args.phase == "pilot":
        seeds = [int(s) for s in cfg["experiment"]["pilot_seeds"]]
    else:
        seeds = [int(s) for s in cfg["experiment"]["seeds"]]

    sc_tag = "_".join(scenarios)
    logger = setup_logger(f"mvp1_5_{args.phase}_{sc_tag}", logs_dir / f"{args.phase}_{sc_tag}.log")
    device = resolve_device(prefer_gpu=True)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    logger.info("=" * 72)
    logger.info("DCLF-MVP-1.5 %s | Device=%s (%s) | Scenarios=%s | Seeds=%s", args.phase.upper(), device, gpu_name, scenarios, seeds)
    logger.info("=" * 72)

    hm = build_calibrated_history_model(mvp1_1_cfg["data"])

    for sc in scenarios:
        for seed in seeds:
            done_marker = per_seed_dir / f"{sc}_seed{seed}_DONE.json"
            if done_marker.exists() and not args.force:
                logger.info("[SKIP] %s | seed=%d already completed", sc, seed)
                continue

            t0 = time.perf_counter()
            try:
                bundle = generate_mvp1_5_dataset(
                    scenario_name=sc,
                    seed=seed,
                    mvp1_1_cfg=mvp1_1_cfg,
                    mvp1_5_cfg=cfg,
                    history_model=hm,
                )
                tv = bundle.training_view()

                # Fit Train-only baseline scales (s_ES, s_VS) once per (scenario, seed)
                tr_t = build_single_traj_score_tensors(
                    tv.Y_train,
                    tv.Y_train_ref,
                    tv.H,
                    tv.C_Y,
                    temporal_lags=cfg["scoring"]["temporal_lags"],
                    normalize_per_lag=bool(cfg["scoring"]["normalize_per_lag"]),
                    include_cross_variable=False,
                    vs_p=float(cfg["scoring"]["vs_p"]),
                    es_beta=float(cfg["scoring"]["es_beta"]),
                    device=device,
                )
                train_scales = fit_train_score_baseline_scales(tr_t, eps=float(cfg["scoring"]["eps"]))

                trained_models: Dict[str, Any] = {}
                train_summary_rows: List[Dict[str, Any]] = []
                curve_rows: List[Dict[str, Any]] = []

                for m_name, m_spec in METHOD_TRAINING_SPECS.items():
                    ckpt_path = ckpt_dir / f"{sc}_seed{seed}_{m_name}.pt"
                    if ckpt_path.exists() and not args.force:
                        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                        net = create_mvp1_5_metric_net(cfg["model"], int(tv.X_train.shape[1])).to(device)
                        net.load_state_dict(payload["state_dict"])
                        net.eval()
                        trained_models[m_name] = net
                        train_summary_rows.append(payload["train_summary"])
                        for h_row in payload["history"]:
                            curve_rows.append({"scenario": sc, "seed": seed, "method": m_name, **h_row})
                        continue

                    res = train_single_trajectory_metric(
                        method_name=m_name,
                        train_view=tv,
                        cfg=cfg,
                        seed=seed,
                        device=device,
                        fixed_train_scales=train_scales if not m_spec["include_cross_var"] else None,
                    )
                    summary_rec = {
                        "scenario": sc,
                        "seed": seed,
                        "method": m_name,
                        "alpha": res.alpha,
                        "include_cross_var": res.include_cross_var,
                        "num_parameters": res.num_parameters,
                        "best_epoch": res.best_epoch,
                        "best_val_loss": res.best_val_loss,
                        "s_es": res.s_es,
                        "s_vs": res.s_vs,
                        "elapsed_sec": res.elapsed_sec,
                        "failed_flag": res.failed_flag,
                        "failure_reasons": ";".join(res.failure_reasons),
                        **{f"diag_{k}": v for k, v in res.final_diagnostics.items()},
                    }
                    torch.save(
                        {
                            "scenario": sc,
                            "seed": seed,
                            "method": m_name,
                            "train_summary": summary_rec,
                            "state_dict": res.state_dict,
                            "history": res.history,
                        },
                        ckpt_path,
                    )
                    net = create_mvp1_5_metric_net(cfg["model"], int(tv.X_train.shape[1])).to(device)
                    net.load_state_dict({k: v.to(device) for k, v in res.state_dict.items()})
                    net.eval()
                    trained_models[m_name] = net
                    train_summary_rows.append(summary_rec)
                    for h_row in res.history:
                        curve_rows.append({"scenario": sc, "seed": seed, "method": m_name, **h_row})

                # Evaluate M0-M7 + ablations across 3 independent Test Reference Banks, ref sizes, Matched & Natural N_eff
                t_ev = time.perf_counter()
                ev_out = evaluate_all_methods_for_seed(
                    bundle=bundle,
                    trained_models=trained_models,
                    train_scales=train_scales,
                    cfg=cfg,
                    device=device,
                )
                ev_sec = time.perf_counter() - t_ev

                pd.DataFrame(train_summary_rows).to_csv(per_seed_dir / f"{sc}_seed{seed}_train_summary.csv", index=False)
                pd.DataFrame(curve_rows).to_csv(raw_dir / f"{sc}_seed{seed}_train_curves.csv", index=False)
                pd.DataFrame(ev_out["bank_summary"]).to_csv(per_seed_dir / f"{sc}_seed{seed}_bank_summary.csv", index=False)
                pd.DataFrame(ev_out["entropy_summary"]).to_csv(per_seed_dir / f"{sc}_seed{seed}_entropy_summary.csv", index=False)
                pd.DataFrame(ev_out["per_query"]).to_csv(raw_dir / f"{sc}_seed{seed}_per_query.csv", index=False)

                bs_df = pd.DataFrame(ev_out["bank_summary"])
                m100 = bs_df[(bs_df["ref_size"] == 600) & (bs_df["regime"] == "matched_neff_100")]
                sw2_m3 = float(m100[m100["method"] == "M3_es_only"]["local_sw2"].mean())
                sw2_m4 = float(m100[m100["method"] == "M4_vs_only"]["local_sw2"].mean())
                sw2_m5 = float(m100[m100["method"] == "M5_es_vs"]["local_sw2"].mean())
                sw2_m2 = float(m100[m100["method"] == "M2_concat_euclidean"]["local_sw2"].mean())
                sw2_m6 = float(m100[m100["method"] == "M6_posterior_oracle"]["local_sw2"].mean())
                n_fail = sum(1 for r in train_summary_rows if r["failed_flag"])

                total_sec = time.perf_counter() - t0
                with open(done_marker, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "scenario": sc,
                            "seed": seed,
                            "total_sec": round(total_sec, 2),
                            "eval_sec": round(ev_sec, 2),
                            "train_scales": train_scales,
                            "n_failed_models": n_fail,
                            "sw2_neff100": {
                                "M2_concat": sw2_m2,
                                "M3_es": sw2_m3,
                                "M4_vs": sw2_m4,
                                "M5_es_vs": sw2_m5,
                                "M6_oracle": sw2_m6,
                            },
                        },
                        f,
                        indent=2,
                    )
                logger.info(
                    "[DONE] %s | seed=%d | %.1fs (eval=%.1fs) | fail=%d | SW2@100: Cat=%.4f ES=%.4f VS=%.4f ES+VS=%.4f Orc=%.4f",
                    sc, seed, total_sec, ev_sec, n_fail, sw2_m2, sw2_m3, sw2_m4, sw2_m5, sw2_m6,
                )
            except Exception as exc:
                logger.error("[ERROR] %s | seed=%d failed: %s\n%s", sc, seed, exc, traceback.format_exc())
                with open(per_seed_dir / f"{sc}_seed{seed}_ERROR.txt", "w", encoding="utf-8") as f:
                    f.write(traceback.format_exc())


if __name__ == "__main__":
    main()
