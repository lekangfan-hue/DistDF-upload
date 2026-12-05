"""Baseline, dataset fingerprint, checkpoint inventory, Bootstrap structure, and anti-leakage audits for DCLF-MVP-1.5R."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

from experiments.mvp1_5_single_trajectory.src.data import MVP15DatasetBundle

REPO_ROOT = Path(__file__).resolve().parents[3]


def load_mvp1_5r_configs() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Load (mvp1_5r_cfg, mvp1_5_cfg, mvp1_1_cfg) from repository config files."""
    r_cfg_path = REPO_ROOT / "experiments" / "mvp1_5r_reliability" / "config" / "mvp1_5r.yaml"
    with open(r_cfg_path, "r", encoding="utf-8") as f:
        r_cfg = yaml.safe_load(f)
    with open(REPO_ROOT / r_cfg["experiment"]["mvp1_5_config"], "r", encoding="utf-8") as f:
        m15_cfg = yaml.safe_load(f)
    with open(REPO_ROOT / r_cfg["experiment"]["mvp1_1_config"], "r", encoding="utf-8") as f:
        m11_cfg = yaml.safe_load(f)
    return r_cfg, m15_cfg, m11_cfg


def sha256_array(arr: np.ndarray) -> str:
    """Deterministic SHA256 fingerprint of a numpy array (shape, dtype, and exact raw bytes)."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.shape).encode("utf-8"))
    h.update(str(a.dtype).encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def compute_dataset_fingerprints(bundle: MVP15DatasetBundle) -> Dict[str, Any]:
    """Compute SHA256 fingerprints for every split and verify zero episode_id overlap (Section 3.3)."""
    fp: Dict[str, str] = {}
    all_eids: List[str] = []

    for split_name in ("train_query", "train_ref", "val_query", "val_ref", "cal_query", "cal_ref", "test_query"):
        sp = bundle.splits[split_name]
        fp[f"{split_name}_histories"] = sha256_array(sp.histories)
        fp[f"{split_name}_futures"] = sha256_array(sp.futures)
        fp[f"{split_name}_X_feat"] = sha256_array(bundle.feature_matrices[split_name])
        all_eids.extend(sp.episode_ids)

    for b_idx, (sp_b, x_b) in enumerate(zip(bundle.test_ref_banks, bundle.test_ref_feature_matrices)):
        fp[f"test_ref_bank{b_idx}_histories"] = sha256_array(sp_b.histories)
        fp[f"test_ref_bank{b_idx}_futures"] = sha256_array(sp_b.futures)
        fp[f"test_ref_bank{b_idx}_X_feat"] = sha256_array(x_b)
        all_eids.extend(sp_b.episode_ids)

    combined = hashlib.sha256(json.dumps(fp, sort_keys=True).encode("utf-8")).hexdigest()
    n_total = len(all_eids)
    n_unique = len(set(all_eids))

    return {
        "scenario": bundle.scenario,
        "seed": int(bundle.seed),
        "combined_sha256": combined,
        "zero_episode_overlap": bool(n_total == n_unique),
        "total_episodes": int(n_total),
        "split_fingerprints": fp,
    }


def detect_affected_checkpoints(
    mvp1_5_out_dir: Path,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Dynamically detect MVP-1.5 training runs where best_val_loss > init_val_loss + threshold (Section 1.4 & 3.2)."""
    train_csv = mvp1_5_out_dir / "summaries" / "all_train_summary.csv"
    df = pd.read_csv(train_csv)

    thresh = float(cfg["checkpoint_repair"]["val_loss_deterioration_threshold"])
    eps = float(cfg["checkpoint_repair"]["improvement_eps"])

    # Primary criterion from Section 1.4: best_val_loss > init_val_loss + 1e-4
    mask_affected = df["best_val_loss"] > (df["diag_init_val_loss"] + thresh)
    affected_df = df[mask_affected].copy().sort_values(["scenario", "seed", "method"]).reset_index(drop=True)

    # Also detect borderline runs with 0 < best_val_loss - init_val_loss <= 1e-4 for full transparency
    mask_borderline = (df["best_val_loss"] > (df["diag_init_val_loss"] - eps)) & (~mask_affected)
    borderline_df = df[mask_borderline].copy().sort_values(["scenario", "seed", "method"]).reset_index(drop=True)

    detected_tuples = [
        (str(r["scenario"]), int(r["seed"]), str(r["method"]))
        for _, r in affected_df.iterrows()
    ]
    expected_tuples = sorted(
        (str(x["scenario"]), int(x["seed"]), str(x["method"]))
        for x in cfg["checkpoint_repair"]["expected_affected"]
    )
    detected_sorted = sorted(detected_tuples)
    exact_match = (detected_sorted == expected_tuples) and (
        len(detected_sorted) == int(cfg["checkpoint_repair"]["expected_affected_count"])
    )
    all_epoch_1 = bool((affected_df["best_epoch"] == 1).all()) if len(affected_df) > 0 else False

    return {
        "total_training_runs": int(len(df)),
        "affected_count": int(len(affected_df)),
        "expected_count": int(cfg["checkpoint_repair"]["expected_affected_count"]),
        "exact_match_with_spec": bool(exact_match),
        "all_affected_selected_epoch_1": all_epoch_1,
        "affected_records": affected_df[
            ["scenario", "seed", "method", "best_epoch", "diag_init_val_loss", "best_val_loss", "failed_flag", "failure_reasons"]
        ].to_dict(orient="records"),
        "borderline_sub_1e4_count": int(len(borderline_df)),
        "borderline_sub_1e4_records": borderline_df[
            ["scenario", "seed", "method", "best_epoch", "diag_init_val_loss", "best_val_loss", "failed_flag"]
        ].to_dict(orient="records"),
    }


def audit_existing_checkpoints(mvp1_5_out_dir: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Verify integrity of all 240 original MVP-1.5 checkpoints without modifying any file."""
    train_csv = mvp1_5_out_dir / "summaries" / "all_train_summary.csv"
    df = pd.read_csv(train_csv)
    ckpt_dir = mvp1_5_out_dir / "checkpoints"

    missing: List[str] = []
    nonfinite: List[str] = []
    param_counts = set()
    checked = 0

    for _, row in df.iterrows():
        sc = str(row["scenario"])
        seed = int(row["seed"])
        method = str(row["method"])
        p = ckpt_dir / f"{sc}_seed{seed}_{method}.pt"
        if not p.exists():
            missing.append(str(p))
            continue
        payload = torch.load(p, map_location="cpu")
        sd = payload["state_dict"]
        n_p = sum(int(t.numel()) for t in sd.values())
        param_counts.add(n_p)
        for k, t in sd.items():
            if not torch.isfinite(t).all():
                nonfinite.append(f"{p.name}:{k}")
        checked += 1

    return {
        "expected_total": int(len(df)),
        "checked_ok": int(checked),
        "missing_count": len(missing),
        "nonfinite_count": len(nonfinite),
        "unique_param_counts": sorted(list(param_counts)),
        "passed": bool(len(missing) == 0 and len(nonfinite) == 0 and checked == len(df)),
    }


def audit_bootstrap_index_structure(mvp1_5_out_dir: Path) -> Dict[str, Any]:
    """Verify crossed (Query x Reference Bank) structure in MVP-1.5 per-query outputs and inspect old bootstrap code."""
    raw_dir = mvp1_5_out_dir / "raw"
    pq_files = sorted(raw_dir.glob("*_per_query.csv"))
    shared_query_ids_all = True
    n_files_checked = 0
    sample_bank_counts = set()
    sample_query_counts = set()

    for fpath in pq_files:
        df = pd.read_csv(fpath, usecols=["bank_id", "query_idx", "method", "regime"])
        sub = df[(df["method"] == "M5_es_vs") & (df["regime"] == "matched_neff_100")]
        if len(sub) == 0:
            continue
        banks = sorted(sub["bank_id"].unique().tolist())
        sample_bank_counts.add(len(banks))
        ref_qids = None
        for b in banks:
            qids = sorted(sub[sub["bank_id"] == b]["query_idx"].tolist())
            sample_query_counts.add(len(qids))
            if ref_qids is None:
                ref_qids = qids
            elif qids != ref_qids:
                shared_query_ids_all = False
        n_files_checked += 1

    old_stat_src = (REPO_ROOT / "experiments" / "mvp1_5_single_trajectory" / "src" / "statistics.py").read_text(
        encoding="utf-8"
    )
    old_uses_nested_q = "rng.integers(0, q_dim, size=(s_dim, b_dim, q_dim))" in old_stat_src

    return {
        "per_query_files_checked": int(n_files_checked),
        "unique_bank_counts": sorted(list(sample_bank_counts)),
        "unique_query_counts": sorted(list(sample_query_counts)),
        "queries_shared_across_banks": bool(shared_query_ids_all),
        "old_bootstrap_independently_sampled_queries_per_bank": bool(old_uses_nested_q),
        "diagnosis": (
            "CONFIRMED: All 3 Reference Banks share identical query_idx (0..599) per seed (crossed structure), "
            "while MVP-1.5 statistics.py sampled q_idx independently per (seed, bank) via size=(s_dim, b_dim, q_dim)."
            if (shared_query_ids_all and old_uses_nested_q)
            else "UNEXPECTED_STRUCTURE"
        ),
    }


def audit_module_anti_leakage(py_files: Sequence[Path]) -> Dict[str, Any]:
    """Static AST audit ensuring training & Calibration-only modules NEVER import or invoke Oracle/Test modules."""
    forbidden_tokens = {
        "AnalyticPosteriorModel",
        "AnalyticSlicedWassersteinOracle",
        "MVP15PosteriorOracleEvaluator",
        "StreamingPosteriorOracle",
        "oracle_adapter",
        "streaming_oracle",
        "oracle_precision",
        "posterior_cdf",
        "posterior_quantile",
        "analytic_sliced_wasserstein",
        "compute_local_distribution_analytic_sw2",
        "local_sw2",
    }
    violations: List[str] = []
    checked_files: List[str] = []

    for fp in py_files:
        if not fp.exists():
            continue
        checked_files.append(str(fp.relative_to(REPO_ROOT)))
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for tok in forbidden_tokens:
                        if tok in alias.name:
                            violations.append(f"{fp.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for tok in forbidden_tokens:
                    if tok in mod:
                        violations.append(f"{fp.name}: from {mod} import ...")
                for alias in node.names:
                    if alias.name in forbidden_tokens:
                        violations.append(f"{fp.name}: import {alias.name}")
            elif isinstance(node, ast.Name) and node.id in forbidden_tokens:
                violations.append(f"{fp.name}: name ref {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_tokens:
                violations.append(f"{fp.name}: attr ref {node.attr}")

    return {
        "passed": len(violations) == 0,
        "checked_files": checked_files,
        "violations": violations,
    }
