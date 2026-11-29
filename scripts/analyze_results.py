#!/usr/bin/env python3
"""Statistical analysis (mean, SD, 95% CI, paired bootstrap) and Figure 1-8 generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment_runner import aggregate_raw_outputs, load_config
from src.visualization import DATASET_ORDER, METHOD_ORDER, generate_all_figures


def mean_std_t_ci(values: np.ndarray, ci_level: float = 0.95) -> Tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return mean, 0.0, mean, mean
    sd = float(np.std(arr, ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.5 + ci_level / 2.0, df=n - 1))
    return mean, sd, mean - t_crit * se, mean + t_crit * se


def paired_bootstrap_test(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 42,
    ci_level: float = 0.95,
) -> Dict[str, float]:
    """Paired bootstrap CI and exact sign-flip permutation p-value for diff = a - b.

    Negative diff means method A has lower (better) error than method B.
    """
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    n = len(diff)
    obs_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    rel_change_pct = float(100.0 * obs_diff / max(abs(float(np.mean(b))), 1e-12))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(diff[idx], axis=1)
    alpha = 1.0 - ci_level
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    # Two-sided exact sign-flip permutation p-value (exact for n <= 12, Monte Carlo otherwise)
    if n <= 12:
        # 2^n combinations (for n=10, 1024 exact combinations)
        signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * n)).T.reshape(-1, n)
        perm_means = np.mean(signs * diff[None, :], axis=1)
        p_perm = float(np.mean(np.abs(perm_means) >= abs(obs_diff) - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_resamples, n))
        perm_means = np.mean(signs * diff[None, :], axis=1)
        p_perm = float((np.sum(np.abs(perm_means) >= abs(obs_diff) - 1e-12) + 1) / (n_resamples + 1))

    # Paired t-test p-value for reference
    if n > 1 and sd_diff > 1e-12:
        t_stat, p_ttest = stats.ttest_rel(a, b)
        cohen_d = obs_diff / sd_diff
    else:
        t_stat, p_ttest, cohen_d = 0.0, 1.0, 0.0

    a_wins = int(np.sum(a < b))
    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff_a_minus_b": obs_diff,
        "sd_diff": sd_diff,
        "rel_change_pct": rel_change_pct,
        "boot_ci95_low": ci_low,
        "boot_ci95_high": ci_high,
        "p_value_signflip": p_perm,
        "p_value_ttest": float(p_ttest),
        "t_stat": float(t_stat),
        "cohen_d_paired": float(cohen_d),
        "a_wins_out_of_n": a_wins,
        "n_seeds": n,
    }


def summarize_main_results(main_df: pd.DataFrame, ci_level: float) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    metrics = [
        ("oracle_sw2", "oracle_sw2_mean"),
        ("oracle_sw2_sq", "oracle_sw2_sq_mean"),
        ("test_es", "test_es_mean"),
        ("n_eff", "n_eff_mean"),
        ("latent_dist", "latent_dist_mean"),
        ("mean_l2_error", "mean_l2_error"),
        ("std_l2_error", "std_l2_error"),
    ]
    for ds in DATASET_ORDER:
        for m in METHOD_ORDER:
            sub = main_df[(main_df["dataset"] == ds) & (main_df["method"] == m)].sort_values("seed")
            if sub.empty:
                continue
            row: Dict[str, Any] = {
                "dataset": ds,
                "method": m,
                "n_seeds": len(sub),
                "K": int(sub["K"].iloc[0]),
                "selected_tau_mode": float(sub["selected_tau"].mode().iloc[0]),
                "selected_tau_mean": float(sub["selected_tau"].mean()),
                "lambda_t_mean": float(sub["lambda_t"].mean()),
                "lambda_t_std": float(sub["lambda_t"].std(ddof=1)) if len(sub) > 1 else 0.0,
                "lambda_f_mean": float(sub["lambda_f"].mean()),
                "lambda_f_std": float(sub["lambda_f"].std(ddof=1)) if len(sub) > 1 else 0.0,
            }
            for short, col in metrics:
                mean, sd, lo, hi = mean_std_t_ci(sub[col].values, ci_level=ci_level)
                row[f"{short}_mean"] = mean
                row[f"{short}_std"] = sd
                row[f"{short}_ci95_low"] = lo
                row[f"{short}_ci95_high"] = hi
            rows.append(row)
    return pd.DataFrame(rows)


def compute_pairwise_comparisons(
    main_df: pd.DataFrame,
    n_resamples: int,
    seed: int,
    ci_level: float,
) -> pd.DataFrame:
    pairs = [
        ("stft", "euclidean"),
        ("concat_euclidean", "euclidean"),
        ("concat_euclidean", "stft"),
        ("future_score_learned", "euclidean"),
        ("future_score_learned", "stft"),
        ("future_score_learned", "concat_euclidean"),
    ]
    rows: List[Dict[str, Any]] = []
    for ds in DATASET_ORDER:
        sub = main_df[main_df["dataset"] == ds]
        for metric_name, col in [
            ("oracle_sw2", "oracle_sw2_mean"),
            ("oracle_sw2_sq", "oracle_sw2_sq_mean"),
            ("test_es", "test_es_mean"),
            ("latent_dist", "latent_dist_mean"),
        ]:
            for m_a, m_b in pairs:
                df_a = sub[sub["method"] == m_a].sort_values("seed")
                df_b = sub[sub["method"] == m_b].sort_values("seed")
                assert list(df_a["seed"]) == list(df_b["seed"]), "Seed alignment mismatch!"
                res = paired_bootstrap_test(
                    df_a[col].values,
                    df_b[col].values,
                    n_resamples=n_resamples,
                    seed=seed,
                    ci_level=ci_level,
                )
                rows.append(
                    {
                        "dataset": ds,
                        "metric": metric_name,
                        "method_a": m_a,
                        "method_b": m_b,
                        **res,
                    }
                )
    return pd.DataFrame(rows)


def summarize_sensitivity(df: pd.DataFrame, param_col: str, ci_level: float) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for ds in DATASET_ORDER:
        sub_ds = df[df["dataset"] == ds]
        for p_val in sorted(sub_ds[param_col].unique()):
            for m in METHOD_ORDER:
                sub = sub_ds[(sub_ds[param_col] == p_val) & (sub_ds["method"] == m)]
                if sub.empty:
                    continue
                sw2_m, sw2_s, sw2_lo, sw2_hi = mean_std_t_ci(sub["oracle_sw2_mean"].values, ci_level)
                es_m, es_s, es_lo, es_hi = mean_std_t_ci(sub["test_es_mean"].values, ci_level)
                neff_m, neff_s, _, _ = mean_std_t_ci(sub["n_eff_mean"].values, ci_level)
                rows.append(
                    {
                        "dataset": ds,
                        param_col: p_val,
                        "method": m,
                        "oracle_sw2_mean": sw2_m,
                        "oracle_sw2_std": sw2_s,
                        "oracle_sw2_ci95_low": sw2_lo,
                        "oracle_sw2_ci95_high": sw2_hi,
                        "test_es_mean": es_m,
                        "test_es_std": es_s,
                        "n_eff_mean": neff_m,
                        "n_eff_std": neff_s,
                    }
                )
    return pd.DataFrame(rows)


def summarize_learned_weights(cfg: Dict[str, Any], ckpt_dir: Path) -> pd.DataFrame:
    seeds = [int(s) for s in cfg["data"]["random_seeds"]]
    rows: List[Dict[str, Any]] = []
    for ds in DATASET_ORDER:
        lam_ts, lam_fs = [], []
        late_time_shares, early_time_shares = [], []
        dc_shares, non_dc_shares, late_stft_shares = [], [], []
        pt_entropies, pf_entropies = [], []
        for s in seeds:
            p = ckpt_dir / f"{ds}_seed{s}_learned_metric.npz"
            if not p.exists():
                continue
            d = np.load(p)
            lam_t = float(d["lambda_t"])
            lam_f = float(d["lambda_f"])
            p_t = d["p_t"]
            p_f = d["p_f"]
            L, D = [int(x) for x in d["history_shape"]]
            n_vars, n_freqs, n_frames = [int(x) for x in d["stft_shape"]]

            pt_by_t = p_t.reshape(L, D).sum(axis=1)  # (L,)
            early_time_shares.append(float(pt_by_t[: L // 4].sum()))
            late_time_shares.append(float(pt_by_t[3 * L // 4 :].sum()))

            pf_3d = p_f.reshape(n_vars, n_freqs, n_frames)
            dc_shares.append(float(pf_3d[:, 0, :].sum()))
            non_dc_shares.append(float(pf_3d[:, 1:, :].sum()))
            late_stft_shares.append(float(pf_3d[:, :, n_frames // 2 :].sum()))

            pt_ent = float(-np.sum(p_t * np.log(np.maximum(p_t, 1e-12))) / np.log(len(p_t)))
            pf_ent = float(-np.sum(p_f * np.log(np.maximum(p_f, 1e-12))) / np.log(len(p_f)))
            pt_entropies.append(pt_ent)
            pf_entropies.append(pf_ent)
            lam_ts.append(lam_t)
            lam_fs.append(lam_f)

        rows.append(
            {
                "dataset": ds,
                "lambda_t_mean": float(np.mean(lam_ts)),
                "lambda_t_std": float(np.std(lam_ts, ddof=1)),
                "lambda_f_mean": float(np.mean(lam_fs)),
                "lambda_f_std": float(np.std(lam_fs, ddof=1)),
                "time_first_quarter_weight_mean": float(np.mean(early_time_shares)),
                "time_last_quarter_weight_mean": float(np.mean(late_time_shares)),
                "stft_dc_bin_weight_mean": float(np.mean(dc_shares)),
                "stft_non_dc_weight_mean": float(np.mean(non_dc_shares)),
                "stft_second_half_frames_weight_mean": float(np.mean(late_stft_shares)),
                "p_t_norm_entropy_mean": float(np.mean(pt_entropies)),
                "p_f_norm_entropy_mean": float(np.mean(pf_entropies)),
            }
        )
    return pd.DataFrame(rows)


def summarize_regime_and_failures(per_query_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    regime_rows: List[Dict[str, Any]] = []
    failure_rows: List[Dict[str, Any]] = []

    for ds in DATASET_ORDER:
        sub = per_query_df[per_query_df["dataset"] == ds].copy()
        # Assign tertiles of regime_scalar using unique query records from euclidean method
        ref_q = sub[sub["method"] == "euclidean"][["seed", "query_idx", "regime_scalar"]].copy()
        q1, q2 = np.quantile(ref_q["regime_scalar"].values, [1.0 / 3.0, 2.0 / 3.0])
        ref_q["regime_bin"] = pd.cut(
            ref_q["regime_scalar"],
            bins=[-np.inf, q1, q2, np.inf],
            labels=["Low", "Medium", "High"],
        )
        sub = sub.merge(ref_q[["seed", "query_idx", "regime_bin"]], on=["seed", "query_idx"], how="left")

        for rbin in ["Low", "Medium", "High"]:
            for m in METHOD_ORDER:
                cell = sub[(sub["regime_bin"] == rbin) & (sub["method"] == m)]
                regime_rows.append(
                    {
                        "dataset": ds,
                        "regime_bin": rbin,
                        "method": m,
                        "n_queries": len(cell),
                        "oracle_sw2_mean": float(cell["oracle_sw2"].mean()),
                        "test_es_mean": float(cell["test_es"].mean()),
                        "latent_dist_mean": float(cell["weighted_latent_dist"].mean()),
                    }
                )

        # Failure analysis: compare future_score_learned vs concat_euclidean query-by-query
        piv = sub.pivot(index=["seed", "query_idx", "regime_scalar", "regime_bin"], columns="method", values="oracle_sw2").reset_index()
        piv["diff_learned_minus_concat"] = piv["future_score_learned"] - piv["concat_euclidean"]
        worse = piv[piv["diff_learned_minus_concat"] > 0]
        better = piv[piv["diff_learned_minus_concat"] < 0]
        failure_rows.append(
            {
                "dataset": ds,
                "total_test_queries": len(piv),
                "learned_better_count": len(better),
                "learned_better_pct": 100.0 * len(better) / max(len(piv), 1),
                "learned_worse_count": len(worse),
                "learned_worse_pct": 100.0 * len(worse) / max(len(piv), 1),
                "mean_gain_when_better": float(-better["diff_learned_minus_concat"].mean()) if len(better) else 0.0,
                "mean_loss_when_worse": float(worse["diff_learned_minus_concat"].mean()) if len(worse) else 0.0,
                "worst_case_degradation": float(piv["diff_learned_minus_concat"].max()),
                "mean_regime_when_worse": float(worse["regime_scalar"].mean()) if len(worse) else float("nan"),
                "mean_regime_when_better": float(better["regime_scalar"].mean()) if len(better) else float("nan"),
            }
        )

    return pd.DataFrame(regime_rows), pd.DataFrame(failure_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze DCLF-MVP1 results and generate figures.")
    parser.add_argument("--config", type=str, default="experiment_config.yaml")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    cfg = load_config(cfg_path)

    # Ensure raw outputs are freshly aggregated
    aggregate_raw_outputs(cfg, PROJECT_ROOT)

    out_dir = PROJECT_ROOT / cfg["project"]["output_dir"]
    raw_dir = out_dir / "raw"
    sum_dir = out_dir / "summary"
    ckpt_dir = out_dir / "checkpoints"
    sum_dir.mkdir(parents=True, exist_ok=True)

    main_df = pd.read_csv(raw_dir / "main_results_all_seeds.csv")
    per_query_df = pd.read_csv(raw_dir / "per_query_all_seeds.csv")
    k_df = pd.read_csv(raw_dir / "k_sensitivity_all_seeds.csv")
    tau_df = pd.read_csv(raw_dir / "tau_sensitivity_all_seeds.csv")

    ci_level = float(cfg["evaluation"].get("ci_level", 0.95))
    n_resamples = int(cfg["evaluation"].get("bootstrap_resamples", 10000))
    boot_seed = int(cfg["evaluation"].get("bootstrap_seed", 42))

    summary_df = summarize_main_results(main_df, ci_level=ci_level)
    pairwise_df = compute_pairwise_comparisons(main_df, n_resamples=n_resamples, seed=boot_seed, ci_level=ci_level)
    k_sum_df = summarize_sensitivity(k_df, "K", ci_level=ci_level)
    tau_sum_df = summarize_sensitivity(tau_df, "tau", ci_level=ci_level)
    weights_df = summarize_learned_weights(cfg, ckpt_dir)
    regime_df, failure_df = summarize_regime_and_failures(per_query_df)

    summary_df.to_csv(sum_dir / "main_summary.csv", index=False)
    pairwise_df.to_csv(sum_dir / "pairwise_paired_bootstrap.csv", index=False)
    k_sum_df.to_csv(sum_dir / "k_sensitivity_summary.csv", index=False)
    tau_sum_df.to_csv(sum_dir / "tau_sensitivity_summary.csv", index=False)
    weights_df.to_csv(sum_dir / "learned_weights_summary.csv", index=False)
    regime_df.to_csv(sum_dir / "regime_breakdown_summary.csv", index=False)
    failure_df.to_csv(sum_dir / "failure_cases_summary.csv", index=False)

    figs = generate_all_figures(
        cfg=cfg,
        project_root=PROJECT_ROOT,
        summary_df=summary_df,
        raw_main_df=main_df,
        per_query_df=per_query_df,
        k_df=k_df,
        tau_df=tau_df,
    )

    print("=== Main Summary (Oracle SW2 & Test Energy Score, 10 Seeds) ===")
    cols = ["dataset", "method", "oracle_sw2_mean", "oracle_sw2_std", "oracle_sw2_sq_mean", "test_es_mean", "n_eff_mean", "latent_dist_mean"]
    print(summary_df[cols].to_string(index=False))

    print("\n=== Key Paired Comparisons on Oracle SW2 ===")
    p_sw2 = pairwise_df[pairwise_df["metric"] == "oracle_sw2"][
        ["dataset", "method_a", "method_b", "mean_diff_a_minus_b", "rel_change_pct", "boot_ci95_low", "boot_ci95_high", "p_value_signflip", "a_wins_out_of_n"]
    ]
    print(p_sw2.to_string(index=False))

    print("\n=== Learned Weights Summary ===")
    print(weights_df.to_string(index=False))

    print(f"\nGenerated {len(figs)} figure files in {out_dir / 'figures'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
