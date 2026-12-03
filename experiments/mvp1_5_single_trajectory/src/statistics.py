"""Pre-registered statistical analysis, 3-level hierarchical bootstrap, and H1-H4 decision engine (Section 10)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from experiments.mvp1_4_finite_sample.src.analysis.confidence_intervals import (
    bootstrap_ci,
    holm_bonferroni_adjust,
    paired_permutation_test,
)


def paired_hierarchical_bootstrap_diff(
    vals_a_sbq: np.ndarray,
    vals_b_sbq: np.ndarray,
    n_resamples: int = 2000,
    ci_level: float = 0.95,
    seed: int = 20261501,
) -> Dict[str, float]:
    """Three-level paired hierarchical bootstrap (Section 10):
      Level 1: resample seeds S (with replacement)
      Level 2: within each sampled seed, resample Reference Banks B (with replacement)
      Level 3: within each sampled (seed, bank), resample Test Queries Q (with replacement)

    Both methods share IDENTICAL resampling indices (s_idx, b_idx, q_idx) for exact pairing.

    Args:
        vals_a_sbq: (S, B, Q) float64 metric values for method A
        vals_b_sbq: (S, B, Q) float64 metric values for method B
    """
    a = np.asarray(vals_a_sbq, dtype=np.float64)
    b = np.asarray(vals_b_sbq, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"Expected equal 3D shapes (S, B, Q), got {a.shape} vs {b.shape}")
    s_dim, b_dim, q_dim = a.shape
    diff = a - b  # (S, B, Q)
    rng = np.random.default_rng(int(seed))

    boot_abs_diff = np.empty(int(n_resamples), dtype=np.float64)
    boot_rel_diff = np.empty(int(n_resamples), dtype=np.float64)

    for r in range(int(n_resamples)):
        s_idx = rng.integers(0, s_dim, size=s_dim)
        b_idx = rng.integers(0, b_dim, size=(s_dim, b_dim))
        q_idx = rng.integers(0, q_dim, size=(s_dim, b_dim, q_dim))
        d_samp = diff[s_idx[:, None, None], b_idx[:, :, None], q_idx]
        b_samp = b[s_idx[:, None, None], b_idx[:, :, None], q_idx]
        m_d = float(np.nanmean(d_samp))
        m_b = float(np.nanmean(b_samp))
        boot_abs_diff[r] = m_d
        boot_rel_diff[r] = m_d / max(abs(m_b), 1e-12)

    alpha = 1.0 - float(ci_level)
    abs_lo, abs_hi = np.quantile(boot_abs_diff, [0.5 * alpha, 1.0 - 0.5 * alpha])
    rel_lo, rel_hi = np.quantile(boot_rel_diff, [0.5 * alpha, 1.0 - 0.5 * alpha])
    mean_a = float(np.nanmean(a))
    mean_b = float(np.nanmean(b))
    mean_d = mean_a - mean_b
    rel_d = mean_d / max(abs(mean_b), 1e-12)
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_d,
        "rel_diff": rel_d,
        "hier_abs_ci95_low": float(abs_lo),
        "hier_abs_ci95_high": float(abs_hi),
        "hier_rel_ci95_low": float(rel_lo),
        "hier_rel_ci95_high": float(rel_hi),
    }


def evaluate_paired_comparison_across_seeds(
    seed_means_a: np.ndarray,
    seed_means_b: np.ndarray,
    lower_is_better: bool = True,
    n_boot: int = 5000,
    seed: int = 20261501,
) -> Dict[str, float]:
    """Seed-level paired statistics: exact sign-flip test, bootstrap CI, wins/10, Cohen's dz."""
    a = np.asarray(seed_means_a, dtype=np.float64)
    b = np.asarray(seed_means_b, dtype=np.float64)
    d = a - b
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    dz = mean_d / max(std_d, 1e-12) if std_d > 0 else 0.0
    rel_pct = 100.0 * mean_d / max(abs(float(np.mean(b))), 1e-12)
    # Positive improvement_pct means method A is BETTER than method B
    improv_pct = -rel_pct if lower_is_better else rel_pct
    wins = int(np.sum(d < 0.0)) if lower_is_better else int(np.sum(d > 0.0))
    lo, hi = bootstrap_ci(d, n_resamples=n_boot, ci_level=0.95, seed=seed)
    p_exact = paired_permutation_test(a, b, seed=seed)
    return {
        "n_seeds": int(len(d)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff_a_minus_b": mean_d,
        "std_diff": std_d,
        "seed_ci95_low": lo,
        "seed_ci95_high": hi,
        "rel_diff_pct": rel_pct,
        "improvement_pct": improv_pct,
        "cohens_dz": dz,
        "wins_a_over_b": wins,
        "p_exact_sign_flip": p_exact,
    }


def evaluate_preregistered_hypotheses_and_decision(
    paired_df: pd.DataFrame,
    bank_df: pd.DataFrame,
    non_inferiority_margin: float = 0.02,
    min_seed_wins_h1: int = 8,
) -> Dict[str, Any]:
    """Evaluate pre-registered H1-H4 and output objective GO / CONDITIONAL GO / NO-GO verdict (Sections 10 & 14)."""
    def _get_row(sc: str, reg: str, met: str = "local_sw2") -> pd.Series:
        sub = paired_df[
            (paired_df["scenario"] == sc)
            & (paired_df["regime"] == reg)
            & (paired_df["method_a"] == "M5_es_vs")
            & (paired_df["method_b"] == "M3_es_only")
            & (paired_df["metric"] == met)
        ]
        if len(sub) == 0:
            raise ValueError(f"Missing paired test row for {sc}, {reg}, {met}")
        return sub.iloc[0]

    # H1: Scenario C, ref_size=600, N_eff=100, M5_es_vs vs M3_es_only Local SW2
    h1_sw2 = _get_row("scenario_c_correlation", "matched_neff_100", "local_sw2")
    h1_sp = _get_row("scenario_c_correlation", "matched_neff_100", "distance_spearman")
    h1_r30 = _get_row("scenario_c_correlation", "matched_neff_100", "recall_at_30")
    h1_sig = bool((h1_sw2["mean_diff_a_minus_b"] < 0.0) and (h1_sw2["p_holm"] < 0.05))
    h1_wins_ok = bool(int(h1_sw2["wins_a_over_b"]) >= int(min_seed_wins_h1))
    h1_passed = bool(h1_sig and h1_wins_ok)

    # H2: Scenarios A, B, D, N_eff=100, non-inferiority <= +2% relative Local SW2 deterioration
    h2_details = {}
    h2_all_point_ok = True
    h2_all_ci_ok = True
    for sc in ("scenario_a_mean", "scenario_b_variance", "scenario_d_tails"):
        r = _get_row(sc, "matched_neff_100", "local_sw2")
        rel_d = float(r["rel_diff_pct"]) / 100.0
        ci_hi_rel = float(r["hier_rel_ci95_high"])
        pt_ok = bool(rel_d <= float(non_inferiority_margin))
        ci_ok = bool(ci_hi_rel <= float(non_inferiority_margin))
        h2_details[sc] = {
            "rel_diff_pct": float(r["rel_diff_pct"]),
            "hier_rel_ci95_high_pct": 100.0 * ci_hi_rel,
            "point_within_2pct": pt_ok,
            "ci95_within_2pct": ci_ok,
            "p_holm": float(r["p_holm"]),
        }
        h2_all_point_ok = h2_all_point_ok and pt_ok
        h2_all_ci_ok = h2_all_ci_ok and ci_ok
    h2_passed = bool(h2_all_point_ok and h2_all_ci_ok)

    # H3: Matched-N_eff=100 and N_eff=300 consistency vs Natural Softmax
    h3_c300 = _get_row("scenario_c_correlation", "matched_neff_300", "local_sw2")
    h3_cnat = _get_row("scenario_c_correlation", "natural_softmax", "local_sw2")
    h3_no_rev_300 = True
    h3_300_details = {}
    for sc in ("scenario_a_mean", "scenario_b_variance", "scenario_c_correlation", "scenario_d_tails"):
        r300 = _get_row(sc, "matched_neff_300", "local_sw2")
        rev = bool((r300["mean_diff_a_minus_b"] > 0.0) and (float(r300["rel_diff_pct"]) > 2.0) and (r300["p_holm"] < 0.05))
        h3_300_details[sc] = {
            "rel_diff_pct": float(r300["rel_diff_pct"]),
            "p_holm": float(r300["p_holm"]),
            "significant_reversal": rev,
        }
        if rev:
            h3_no_rev_300 = False
    h3_passed = bool(h1_sig and (h3_c300["mean_diff_a_minus_b"] <= 0.0) and h3_no_rev_300)

    # H4: Directional consistency across 3 independent Test Reference Banks (ref_size=600, matched_neff_100)
    b600 = bank_df[(bank_df["ref_size"] == 600) & (bank_df["regime"] == "matched_neff_100")]
    h4_banks = {}
    c_bank_improved = 0
    for bid in sorted(b600["bank_id"].unique().tolist()):
        sub = b600[(b600["scenario"] == "scenario_c_correlation") & (b600["bank_id"] == bid)]
        m5 = float(sub[sub["method"] == "M5_es_vs"]["local_sw2"].mean())
        m3 = float(sub[sub["method"] == "M3_es_only"]["local_sw2"].mean())
        diff = m5 - m3
        if diff < 0.0:
            c_bank_improved += 1
        h4_banks[f"bank_{int(bid)}"] = {"m5_sw2": m5, "m3_sw2": m3, "diff": diff, "improved": bool(diff < 0.0)}
    h4_passed = bool(c_bank_improved == len(h4_banks) and len(h4_banks) >= 3)

    # Strict GO / CONDITIONAL GO / NO-GO decision (Section 10 & 14)
    if h1_passed and h2_passed and h3_passed and h4_passed:
        decision = "GO"
        rationale = (
            "All pre-registered MVP-1.5 criteria passed under single-trajectory zero-Oracle training: "
            "statistically significant Scenario C Local SW2 gain at Matched-N_eff=100 (>=8/10 seeds, all 3 banks), "
            "<=2% non-inferiority across A/B/D, and no reversal at N_eff=300."
        )
    elif h1_passed or (h1_sw2["mean_diff_a_minus_b"] < 0.0 and h1_sw2["p_exact_sign_flip"] < 0.05 and h4_passed):
        decision = "CONDITIONAL GO"
        rationale = (
            "Single-trajectory ES+VS demonstrates structure-specific benefit in Scenario C or under restricted "
            "regimes, but does not simultaneously satisfy all 6 pre-registered global criteria; narrow scope required."
        )
    else:
        decision = "NO-GO"
        rationale = (
            "Under single-trajectory zero-Oracle supervision at Matched-N_eff=100, ES+VS did not achieve the "
            "pre-registered statistically significant Local SW2 gain in Scenario C; local conditional distribution "
            "estimation / single-trajectory supervision mechanism must be reconsidered before MVP-2."
        )

    return {
        "decision": decision,
        "rationale": rationale,
        "H1": {
            "passed": h1_passed,
            "sig_holm": h1_sig,
            "wins_over_10": int(h1_sw2["wins_a_over_b"]),
            "sw2_diff": float(h1_sw2["mean_diff_a_minus_b"]),
            "sw2_improvement_pct": float(h1_sw2["improvement_pct"]),
            "sw2_p_exact": float(h1_sw2["p_exact_sign_flip"]),
            "sw2_p_holm": float(h1_sw2["p_holm"]),
            "spearman_diff": float(h1_sp["mean_diff_a_minus_b"]),
            "recall30_diff": float(h1_r30["mean_diff_a_minus_b"]),
        },
        "H2": {
            "passed": h2_passed,
            "all_point_within_2pct": h2_all_point_ok,
            "all_ci95_within_2pct": h2_all_ci_ok,
            "per_scenario": h2_details,
        },
        "H3": {
            "passed": h3_passed,
            "c_neff300_sw2_diff": float(h3_c300["mean_diff_a_minus_b"]),
            "c_neff300_p_holm": float(h3_c300["p_holm"]),
            "c_natural_sw2_diff": float(h3_cnat["mean_diff_a_minus_b"]),
            "neff300_per_scenario": h3_300_details,
        },
        "H4": {
            "passed": h4_passed,
            "banks_improved": c_bank_improved,
            "total_banks": len(h4_banks),
            "per_bank": h4_banks,
        },
    }
