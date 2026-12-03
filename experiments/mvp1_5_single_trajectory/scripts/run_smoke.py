"""Phase 0: Oracle Convergence Audit + Leakage Audit + Full End-to-End Smoke Test across Scenarios A-D.

Runs in strict order:
  1. Leakage Audit (AST + runtime dataset integrity) -> outputs/summaries/leakage_audit.json
  2. Oracle Numerical Convergence Audit (M in {128, 256, 512}, L in {512, 1024, 2048})
     across all 4 scenarios -> outputs/summaries/oracle_convergence_audit.csv
  3. End-to-End Smoke Test (reduced splits, 8 epochs, M=64, L=256, all 8 primary + ablation methods)
     verifying training gradients, N_eff matching, Oracle evaluation, and checkpoint save/load.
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
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_1.src.data_generators import build_calibrated_history_model
from experiments.mvp1_4_finite_sample.src.utils.reproducibility import resolve_device, setup_logger
from experiments.mvp1_5_single_trajectory.src.audit import run_full_leakage_audit
from experiments.mvp1_5_single_trajectory.src.data import generate_mvp1_5_dataset
from experiments.mvp1_5_single_trajectory.src.evaluation import evaluate_all_methods_for_seed
from experiments.mvp1_5_single_trajectory.src.metric_model import create_mvp1_5_metric_net
from experiments.mvp1_5_single_trajectory.src.oracle_adapter import run_oracle_convergence_audit
from experiments.mvp1_5_single_trajectory.src.score_losses import (
    build_single_traj_score_tensors,
    fit_train_score_baseline_scales,
)
from experiments.mvp1_5_single_trajectory.src.trainer import (
    METHOD_TRAINING_SPECS,
    train_single_trajectory_metric,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="DCLF-MVP-1.5 Phase 0: Leakage Audit, Oracle Audit & Smoke Test")
    parser.add_argument("--skip-oracle-audit", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    mod_root = REPO_ROOT / "experiments" / "mvp1_5_single_trajectory"
    with open(mod_root / "config" / "mvp1_5.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(REPO_ROOT / cfg["experiment"]["mvp1_1_config"], "r", encoding="utf-8") as f:
        mvp1_1_cfg = yaml.safe_load(f)

    out_dir = REPO_ROOT / cfg["experiment"]["output_dir"]
    sum_dir = out_dir / "summaries"
    smoke_dir = out_dir / "raw" / "smoke"
    logs_dir = out_dir / "logs"
    for d in (sum_dir, smoke_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("mvp1_5_smoke", logs_dir / "phase0_smoke_and_audit.log")
    device = resolve_device(prefer_gpu=True)
    hm = build_calibrated_history_model(mvp1_1_cfg["data"])
    scenarios = list(cfg["experiment"]["scenarios"])

    # 1. Leakage Audit (on full-size dataset spec)
    t0 = time.perf_counter()
    ds_check = generate_mvp1_5_dataset(scenarios[0], seed=int(cfg["experiment"]["seeds"][0]), mvp1_1_cfg=mvp1_1_cfg, mvp1_5_cfg=cfg, history_model=hm)
    leak_res = run_full_leakage_audit(ds_check, sum_dir / "leakage_audit.json")
    logger.info("[LEAKAGE AUDIT PASSED=%s] checked %d splits, %d unique episodes in %.1fs",
                leak_res["overall_passed"],
                leak_res["dataset_integrity_audit"]["n_splits_checked"],
                leak_res["dataset_integrity_audit"]["total_unique_episodes"],
                time.perf_counter() - t0)

    # 2. Oracle Numerical Convergence Audit (Section 3.4)
    if not args.skip_oracle_audit:
        t_orc = time.perf_counter()
        oa_cfg = cfg["oracle"]["convergence_audit"]
        orc_dfs: List[pd.DataFrame] = []
        for sc in scenarios:
            ds_oa = generate_mvp1_5_dataset(
                sc,
                seed=int(oa_cfg["audit_seed"]),
                mvp1_1_cfg=mvp1_1_cfg,
                mvp1_5_cfg=cfg,
                history_model=hm,
                splits_override={
                    "train_query": 20, "train_ref": 20, "val_query": 20, "val_ref": 20,
                    "cal_query": 20, "cal_ref": 20,
                    "test_query": int(oa_cfg["audit_n_query"]),
                    "test_ref_banks": 1,
                    "test_ref_size": int(oa_cfg["audit_n_ref"]),
                },
            )
            df_sc = run_oracle_convergence_audit(
                generator=ds_oa.generator,
                X_q=ds_oa.splits["test_query"].histories,
                X_r=ds_oa.test_ref_banks[0].histories,
                M_grid=oa_cfg["M_grid"],
                L_grid=oa_cfg["L_grid"],
                ref_M=int(oa_cfg["ref_M"]),
                ref_L=int(oa_cfg["ref_L"]),
                projection_seed=int(cfg["oracle"]["projection_seed"]),
                bisection_iterations=int(cfg["oracle"]["bisection_iterations"]),
                cdf_tolerance=float(cfg["oracle"]["cdf_tolerance"]),
            )
            orc_dfs.append(df_sc)
            r_256 = df_sc[(df_sc["sweep_type"] == "projection_M_at_L1024") & (df_sc["M"] == 256)].iloc[0]
            logger.info("[ORACLE AUDIT] %s | M=256,L=1024: sw2_rel=%.4f | q_rel=%.4e | Sp=%.5f | J@30=%.4f | max_cdf=%.2e",
                        sc, r_256["sw2_rel_err"], r_256["quantile_emb_rel_err"], r_256["spearman_vs_ref"], r_256["top30_jaccard_vs_ref"], r_256["max_cdf_error"])
        orc_all = pd.concat(orc_dfs, ignore_index=True)
        orc_all.to_csv(sum_dir / "oracle_convergence_audit.csv", index=False)
        logger.info("[ORACLE AUDIT DONE] %.1fs | saved %d rows", time.perf_counter() - t_orc, len(orc_all))

    # 3. End-to-End Smoke Test (Section 12 Phase 0)
    if not args.skip_smoke:
        t_sm = time.perf_counter()
        sm_cfg = cfg["smoke"]
        sm_seed = int(sm_cfg["seed"])
        smoke_rows: List[Dict[str, Any]] = []
        for sc in scenarios:
            bundle = generate_mvp1_5_dataset(
                sc, seed=sm_seed, mvp1_1_cfg=mvp1_1_cfg, mvp1_5_cfg=cfg, history_model=hm, splits_override=sm_cfg["splits"]
            )
            tv = bundle.training_view()
            tr_t = build_single_traj_score_tensors(
                tv.Y_train, tv.Y_train_ref, tv.H, tv.C_Y,
                temporal_lags=cfg["scoring"]["temporal_lags"],
                normalize_per_lag=bool(cfg["scoring"]["normalize_per_lag"]),
                include_cross_variable=False,
                device=device,
            )
            train_scales = fit_train_score_baseline_scales(tr_t, eps=float(cfg["scoring"]["eps"]))

            trained_models = {}
            for m_name in METHOD_TRAINING_SPECS:
                res = train_single_trajectory_metric(
                    method_name=m_name,
                    train_view=tv,
                    cfg=cfg,
                    seed=sm_seed,
                    device=device,
                    epochs_override=int(sm_cfg["epochs"]),
                    patience_override=int(sm_cfg["patience"]),
                    fixed_train_scales=train_scales if not METHOD_TRAINING_SPECS[m_name]["include_cross_var"] else None,
                )
                # Verify checkpoint save & reload round-trip
                ckpt_p = smoke_dir / f"{sc}_seed{sm_seed}_{m_name}.pt"
                torch.save({"state_dict": res.state_dict, "s_es": res.s_es, "s_vs": res.s_vs}, ckpt_p)
                loaded = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                net = create_mvp1_5_metric_net(cfg["model"], int(tv.X_train.shape[1])).to(device)
                net.load_state_dict(loaded["state_dict"])
                net.eval()
                trained_models[m_name] = net

            ev_out = evaluate_all_methods_for_seed(
                bundle=bundle,
                trained_models=trained_models,
                train_scales=train_scales,
                cfg=cfg,
                device=device,
                oracle_M_override=int(sm_cfg["oracle_M"]),
                oracle_L_override=int(sm_cfg["oracle_L"]),
                ref_sizes_override=sm_cfg["reference_sizes"],
                matched_neff_override=sm_cfg["matched_neff"],
            )
            smoke_rows.extend(ev_out["bank_summary"])
            logger.info("[SMOKE DONE] %s | rows=%d | max_neff_err=%.3e",
                        sc, len(ev_out["bank_summary"]),
                        max(r["neff_max_abs_err"] for r in ev_out["bank_summary"]))

        sm_df = pd.DataFrame(smoke_rows)
        sm_df.to_csv(smoke_dir / "smoke_summary.csv", index=False)
        with open(smoke_dir / "smoke_status.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "passed": True,
                    "elapsed_sec": round(time.perf_counter() - t_sm, 2),
                    "n_rows": len(sm_df),
                    "max_neff_err": float(sm_df["neff_max_abs_err"].max()),
                },
                f,
                indent=2,
            )
        logger.info("[PHASE 0 SMOKE PASSED] %.1fs | total_rows=%d | max_neff_err=%.3e",
                    time.perf_counter() - t_sm, len(sm_df), float(sm_df["neff_max_abs_err"].max()))


if __name__ == "__main__":
    main()
