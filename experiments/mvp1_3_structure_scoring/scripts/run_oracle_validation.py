"""Phase 2A: High-precision Analytic Oracle convergence sweep & ES QMC G-matrix precomputation.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/mvp1_3_structure_scoring/scripts/run_oracle_validation.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    build_calibrated_history_model,
    create_mvp1_3_generator,
    generate_mvp1_1_splits,
)
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_sliced_wasserstein import (
    run_oracle_precision_sweep,
)
from experiments.mvp1_3_structure_scoring.src.scoring.energy_score import (
    precompute_component_es_matrix_qmc,
)
from experiments.mvp1_3_structure_scoring.src.utils.reproducibility import (
    load_mvp1_3_configs,
    resolve_device,
)


def main() -> None:
    mod_root = REPO_ROOT / "experiments" / "mvp1_3_structure_scoring"
    cfgs = load_mvp1_3_configs(mod_root / "config")
    exp_cfg = cfgs["experiment"]["experiment"]
    orc_cfg = cfgs["oracle"]["oracle"]
    score_cfg = cfgs["scoring"]["scoring"]

    with open(REPO_ROOT / exp_cfg["mvp1_1_config"], "r", encoding="utf-8") as f:
        mvp1_1_cfg = yaml.safe_load(f)

    out_dir = REPO_ROOT / exp_cfg["output_dir"] / "oracle"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(prefer_gpu=True)

    hm = build_calibrated_history_model(mvp1_1_cfg["data"])
    conv_cfg = orc_cfg["convergence"]
    n_q = int(conv_cfg["query_subset_size"])
    n_r = int(conv_cfg["reference_subset_size"])
    conv_seed = int(conv_cfg["seed"])

    all_scenarios = list(exp_cfg["scenarios"]) + list(exp_cfg.get("auxiliary_scenarios", []))

    # 1. Precompute high-precision ES QMC G-matrices (2^12..2^18 x 4 scrambles) for all scenarios
    print("=== Step 1: Scrambled Sobol QMC ES Component Matrices (2^12..2^18 x 4 scrambles) ===")
    es_cfg = score_cfg["energy_score"]
    es_conv_dfs = []
    for sc in all_scenarios:
        t0 = time.perf_counter()
        gen = create_mvp1_3_generator(sc, mvp1_1_cfg["data"], hm)
        res = precompute_component_es_matrix_qmc(
            generator=gen,
            power_levels=es_cfg["qmc_power_levels"],
            n_scrambles=int(es_cfg["qmc_scrambles"]),
            beta=float(es_cfg["beta"]),
            batch_size=int(es_cfg["qmc_batch_size"]),
            seed=int(es_cfg["qmc_seed"]),
            device=device,
        )
        np.savez(
            out_dir / f"{sc}_es_G_matrix_p{res.power_level}.npz",
            G_matrix=res.G_matrix,
            G_std_err=res.G_std_err,
            beta=np.array(res.beta),
            power_level=np.array(res.power_level),
            n_scrambles=np.array(res.n_scrambles),
        )
        es_conv_dfs.append(res.convergence_df)
        last = res.convergence_df.iloc[-1]
        print(
            f"  [{sc}] p={res.power_level} done in {time.perf_counter()-t0:.1f}s | "
            f"max_SE={last['max_scramble_se']:.2e} | pure_ES_div=[{last['pure_offdiag_es_div_min']:.4f}, {last['pure_offdiag_es_div_max']:.4f}]"
        )

    es_conv_df = pd.concat(es_conv_dfs, ignore_index=True)
    es_conv_df.to_csv(out_dir / "es_qmc_convergence.csv", index=False)

    # 2. Analytic Posterior Oracle SW2 convergence sweep (M in [128,256,512], L in [512,1024,2048])
    print("\n=== Step 2: Analytic Posterior Oracle SW2 Convergence Sweep (Ref M=512, L=2048) ===")
    sweep_dfs = []
    for sc in exp_cfg["scenarios"]:
        t0 = time.perf_counter()
        gen = create_mvp1_3_generator(sc, mvp1_1_cfg["data"], hm)
        splits = generate_mvp1_1_splits(gen, mvp1_1_cfg["data"], seed=conv_seed)
        X_q = splits["test"].histories[:n_q]
        X_r = splits["reference"].histories[:n_r]
        df_s = run_oracle_precision_sweep(
            generator=gen,
            X_q=X_q,
            X_r=X_r,
            projection_counts=conv_cfg["projection_counts"],
            quantile_counts=conv_cfg["quantile_counts"],
            fixed_L_for_M=int(conv_cfg["fixed_L_for_M_sweep"]),
            fixed_M_for_L=int(conv_cfg["fixed_M_for_L_sweep"]),
            ref_M=int(conv_cfg["reference_M"]),
            ref_L=int(conv_cfg["reference_L"]),
            projection_seed=int(orc_cfg["random_seed"]),
            bisection_iterations=int(orc_cfg["bisection_iterations"]),
            cdf_tolerance=float(orc_cfg["cdf_tolerance"]),
        )
        sweep_dfs.append(df_s)
        base_row = df_s[(df_s["sweep_type"] == "projection_M") & (df_s["M"] == int(orc_cfg["projection_count"]))].iloc[0]
        print(
            f"  [{sc}] sweep done in {time.perf_counter()-t0:.1f}s | "
            f"at (M={base_row['M']},L={base_row['L']}): rel_frob={base_row['rel_frobenius_err']:.4f}, "
            f"Spearman={base_row['spearman_vs_ref']:.5f}, J@30={base_row['top30_jaccard_vs_ref']:.4f}, "
            f"max_cdf={base_row['max_cdf_error']:.2e}"
        )

    sweep_df = pd.concat(sweep_dfs, ignore_index=True)
    sweep_df.to_csv(out_dir / "oracle_convergence_sweep.csv", index=False)
    print(f"\nSaved Oracle validation outputs to {out_dir}")


if __name__ == "__main__":
    main()
