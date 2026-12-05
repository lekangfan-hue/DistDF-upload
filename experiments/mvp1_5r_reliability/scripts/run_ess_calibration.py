"""Phase 3: Strictly Calibration-Only ESS & Temperature Calibration Runner (Section 6 & 9).

Fits ALL deployment temperature policies strictly on the Calibration split (ZERO Test data, ZERO Oracle):
  1. Expanded Natural Softmax over tau_candidates=[0.025..25.6] (flagging boundary hits)
  2. Global-Matched-N_eff via exact bisection for r in {0.50, 0.75, 0.90}
  3. ESS-floor-constrained Calibration for r in {0.50, 0.75, 0.90}

Note: Only M6_posterior_oracle (theoretical diagnostic upper bound, NOT a learned deployable model)
uses Calibration Oracle distance for its own diagnostic calibration; ALL learned & fixed methods
(M0, M1, M2, M3, M4, M5, A1, A2, A3) are 100% Oracle-free and Test-free!

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/run_ess_calibration.py --phase smoke
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_5r_reliability/scripts/run_ess_calibration.py --phase formal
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
from experiments.mvp1_5_single_trajectory.src.metric_model import (
    compute_fixed_or_learned_distance_matrix,
    create_mvp1_5_metric_net,
)
from experiments.mvp1_5_single_trajectory.src.score_losses import (
    build_single_traj_score_tensors,
    fit_train_score_baseline_scales,
)
from experiments.mvp1_5_single_trajectory.src.trainer import METHOD_TRAINING_SPECS
from experiments.mvp1_5r_reliability.src.audit import (
    audit_module_anti_leakage,
    load_mvp1_5r_configs,
)
from experiments.mvp1_5r_reliability.src.checkpoint_repair import load_effective_checkpoint
from experiments.mvp1_5r_reliability.src.ess_calibration import (
    fit_all_calibration_policies_for_method,
)
from experiments.mvp1_5r_reliability.src.streaming_oracle import StreamingPosteriorOracle


def main() -> None:
    parser = argparse.ArgumentParser(description="DCLF-MVP-1.5R Phase 3: Calibration-Only ESS Calibration")
    parser.add_argument("--phase", choices=["smoke", "formal"], default="formal")
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    r_cfg, m15_cfg, m11_cfg = load_mvp1_5r_configs()
    mvp1_5_out = REPO_ROOT / r_cfg["experiment"]["mvp1_5_output_dir"]
    out_dir = REPO_ROOT / r_cfg["experiment"]["output_dir"]
    cal_dir = out_dir / "calibration"
    sum_dir = out_dir / "summaries"
    log_dir = out_dir / "logs"
    for d in (cal_dir, sum_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Mandatory static anti-leakage gate on ess_calibration.py
    src_dir = REPO_ROOT / "experiments" / "mvp1_5r_reliability" / "src"
    leak = audit_module_anti_leakage([src_dir / "ess_calibration.py"])
    if not leak["passed"]:
        raise RuntimeError(f"Static anti-leakage check failed on ess_calibration.py: {leak['violations']}")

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

    logger = setup_logger(f"mvp1_5r_phase3_{args.phase}", log_dir / f"phase3_calibration_{args.phase}.log")
    device = resolve_device(prefer_gpu=True)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    logger.info("=" * 72)
    logger.info("DCLF-MVP-1.5R Phase 3 (%s) | Device=%s (%s) | Scenarios=%s | Seeds=%s",
                args.phase.upper(), device, gpu_name, scenarios, seeds)
    logger.info("=" * 72)

    hm = build_calibrated_history_model(m11_cfg["data"])
    cal_cfg = r_cfg["calibration"]
    sc_cfg = m15_cfg["scoring"]
    m_cfg = m15_cfg["model"]
    ev_cfg = r_cfg["evaluation"]

    methods_all = list(ev_cfg["methods_primary"]) + list(ev_cfg["methods_ablation"])

    all_policy_rows: List[Dict[str, Any]] = []
    all_curve_rows: List[Dict[str, Any]] = []

    for sc in scenarios:
        for seed in seeds:
            pol_json = cal_dir / f"{prefix}{sc}_seed{seed}_calibration_policies.json"
            if pol_json.exists() and not args.force:
                logger.info("[SKIP] %s seed=%d calibration already exists", sc, seed)
                continue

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

            # Train-only score normalization scales (s_ES, s_VS)
            tv = bundle.training_view()
            tr_t = build_single_traj_score_tensors(
                tv.Y_train, tv.Y_train_ref, tv.H, tv.C_Y,
                temporal_lags=sc_cfg["temporal_lags"],
                normalize_per_lag=bool(sc_cfg["normalize_per_lag"]),
                include_cross_variable=False,
                vs_p=float(sc_cfg["vs_p"]),
                es_beta=float(sc_cfg["es_beta"]),
                device=device,
            )
            train_scales = fit_train_score_baseline_scales(tr_t, eps=float(sc_cfg["eps"]))

            # Calibration single-trajectory proper score tensors (ZERO Test, ZERO Oracle)
            cal_q_sp = bundle.splits["cal_query"]
            cal_r_sp = bundle.splits["cal_ref"]
            cal_tensors = build_single_traj_score_tensors(
                query_futures=cal_q_sp.futures,
                ref_futures=cal_r_sp.futures,
                H=int(bundle.generator.H),
                C_Y=int(bundle.generator.C_Y),
                temporal_lags=sc_cfg["temporal_lags"],
                normalize_per_lag=bool(sc_cfg["normalize_per_lag"]),
                include_cross_variable=False,
                vs_p=float(sc_cfg["vs_p"]),
                es_beta=float(sc_cfg["es_beta"]),
                device=device,
            )

            # Calibration Oracle distance strictly for theoretical diagnostic upper bound M6_posterior_oracle ONLY
            cal_oracle_dist = None
            if "M6_posterior_oracle" in methods_all:
                m_cal_orc = 64 if is_smoke else 256
                l_cal_orc = 256 if is_smoke else 1024
                so = StreamingPosteriorOracle(
                    generator=bundle.generator,
                    max_projections=m_cal_orc,
                    projection_seed=int(r_cfg["oracle"]["projection_seeds"][0]),
                    device=device,
                )
                cal_oracle_dist, _ = so.streaming_distance_matrix(
                    cal_q_sp.histories, cal_r_sp.histories, M=m_cal_orc, L=l_cal_orc
                )

            # Load effective models (repaired for the 13 affected, untouched for the rest)
            in_dim = int(bundle.feature_matrices["cal_query"].shape[1])
            trained_models: Dict[str, Any] = {}
            for m_name in METHOD_TRAINING_SPECS:
                sd, _ = load_effective_checkpoint(
                    scenario=sc,
                    seed=seed,
                    method=m_name,
                    mvp1_5_out_dir=mvp1_5_out,
                    mvp1_5r_out_dir=out_dir,
                    use_repaired=True,
                )
                net = create_mvp1_5_metric_net(m_cfg, input_dim=in_dim).to(device)
                net.load_state_dict({k: v.to(device) for k, v in sd.items()})
                net.eval()
                trained_models[m_name] = net

            policies_out: Dict[str, Any] = {}
            for m_name in methods_all:
                cal_d = compute_fixed_or_learned_distance_matrix(
                    method=m_name,
                    query_bundle=bundle.feature_bundles["cal_query"],
                    ref_bundle=bundle.feature_bundles["cal_ref"],
                    x_query=bundle.feature_matrices["cal_query"],
                    x_ref=bundle.feature_matrices["cal_ref"],
                    model=trained_models.get(m_name),
                    oracle_dist_matrix=cal_oracle_dist if m_name == "M6_posterior_oracle" else None,
                    device=device,
                )
                pol = fit_all_calibration_policies_for_method(
                    cal_dist_matrix=cal_d,
                    cal_tensors=cal_tensors,
                    s_es=float(train_scales["s_es"]),
                    s_vs=float(train_scales["s_vs"]),
                    tau_candidates=cal_cfg["tau_candidates"],
                    global_neff_ratios=cal_cfg["global_neff_ratios"],
                    ess_floor_ratios=cal_cfg["ess_floor_ratios"],
                    cal_query_eids=cal_q_sp.episode_ids,
                    cal_ref_eids=cal_r_sp.episode_ids,
                    cal_score_alpha=float(cal_cfg["cal_score_alpha"]),
                    dist_eps=float(m_cfg.get("dist_norm_eps", 1.0e-8)),
                    score_eps=float(sc_cfg.get("eps", 1.0e-8)),
                    ess_floor_grid_points=int(cal_cfg.get("ess_floor_grid_points", 61)),
                    n_bisect=int(cal_cfg.get("bisect_iterations", 60)),
                )
                # Convert float dict keys to string for clean JSON serialization
                pol_json_ready = {
                    "is_uniform": pol["is_uniform"],
                    "natural_softmax": pol["natural_softmax"],
                    "global_matched_neff": {str(k): v for k, v in pol["global_matched_neff"].items()},
                    "ess_floor_constrained": {str(k): v for k, v in pol["ess_floor_constrained"].items()},
                    "tau_curve": pol["tau_curve"],
                }
                policies_out[m_name] = pol_json_ready

            payload = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "phase": args.phase,
                "scenario": sc,
                "seed": seed,
                "train_scales": train_scales,
                "cal_n_query": int(len(cal_q_sp)),
                "cal_n_ref": int(len(cal_r_sp)),
                "policies": policies_out,
            }
            with open(pol_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

            dt = time.perf_counter() - t0
            m3_nat = policies_out["M3_es_only"]["natural_softmax"]
            m5_nat = policies_out["M5_es_vs"]["natural_softmax"]
            logger.info(
                "[DONE] %-22s s=%d | %.1fs | Nat tau: M3=%.3f(N=%.1f,%s) M5=%.3f(N=%.1f,%s)",
                sc, seed, dt,
                m3_nat["tau"], m3_nat["cal_neff_mean"], m3_nat["boundary_flag"],
                m5_nat["tau"], m5_nat["cal_neff_mean"], m5_nat["boundary_flag"],
            )

    # Aggregate all calibration policy JSONs into summary CSVs
    for jf in sorted(cal_dir.glob(f"{prefix}*_calibration_policies.json")):
        with open(jf, "r", encoding="utf-8") as f:
            pay = json.load(f)
        sc = pay["scenario"]
        seed = int(pay["seed"])
        for m_name, pol in pay["policies"].items():
            if pol["is_uniform"]:
                continue
            nat = pol["natural_softmax"]
            all_policy_rows.append(
                {
                    "scenario": sc,
                    "seed": seed,
                    "method": m_name,
                    "policy_type": "natural_softmax",
                    "target_ratio": float("nan"),
                    "target_neff": float("nan"),
                    "tau": float(nat["tau"]),
                    "cal_score": float(nat["cal_score"]),
                    "cal_es": float(nat["cal_es"]),
                    "cal_vs": float(nat["cal_vs"]),
                    "cal_neff_mean": float(nat["cal_neff_mean"]),
                    "cal_neff_median": float(nat["cal_neff_median"]),
                    "cal_abs_err": 0.0,
                    "hit_boundary": bool(nat["hit_boundary"]),
                    "boundary_flag": str(nat["boundary_flag"]),
                }
            )
            for r_str, gm in pol["global_matched_neff"].items():
                all_policy_rows.append(
                    {
                        "scenario": sc,
                        "seed": seed,
                        "method": m_name,
                        "policy_type": f"global_matched_r{int(round(float(r_str)*100)):02d}",
                        "target_ratio": float(r_str),
                        "target_neff": float(gm["target_neff"]),
                        "tau": float(gm["tau"]),
                        "cal_score": float(gm["cal_score"]),
                        "cal_es": float(gm["cal_es"]),
                        "cal_vs": float(gm["cal_vs"]),
                        "cal_neff_mean": float(gm["cal_neff_mean"]),
                        "cal_neff_median": float(gm["cal_neff_median"]),
                        "cal_abs_err": float(gm["cal_abs_err"]),
                        "hit_boundary": bool(gm["boundary_hit"] != "none"),
                        "boundary_flag": str(gm["boundary_hit"]),
                    }
                )
            for r_str, ef in pol["ess_floor_constrained"].items():
                all_policy_rows.append(
                    {
                        "scenario": sc,
                        "seed": seed,
                        "method": m_name,
                        "policy_type": f"ess_floor_r{int(round(float(r_str)*100)):02d}",
                        "target_ratio": float(r_str),
                        "target_neff": float(ef["target_neff"]),
                        "tau": float(ef["tau"]),
                        "cal_score": float(ef["cal_score"]),
                        "cal_es": float(ef["cal_es"]),
                        "cal_vs": float(ef["cal_vs"]),
                        "cal_neff_mean": float(ef["cal_neff_mean"]),
                        "cal_neff_median": float(ef["cal_neff_median"]),
                        "cal_abs_err": 0.0,
                        "hit_boundary": bool(ef["hit_upper_boundary"]),
                        "boundary_flag": "floor_binding" if ef["floor_constraint_binding"] else "interior_or_upper",
                    }
                )
            for pt in pol["tau_curve"]:
                all_curve_rows.append({"scenario": sc, "seed": seed, "method": m_name, **pt})

    if all_policy_rows:
        pd.DataFrame(all_policy_rows).to_csv(sum_dir / f"{prefix}calibration_policies_summary.csv", index=False)
    if all_curve_rows:
        pd.DataFrame(all_curve_rows).to_csv(cal_dir / f"{prefix}calibration_tau_curves.csv", index=False)
    logger.info("Phase 3 (%s) COMPLETE | saved %d policy records", args.phase.upper(), len(all_policy_rows))


if __name__ == "__main__":
    main()
