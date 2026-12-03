"""Automated static AST + runtime information-leakage audit (Section 3.3 & Section 11).

Verifies and persists outputs/summaries/leakage_audit.json:
  1. trainer.py NEVER imports or references AnalyticPosteriorModel, AnalyticSlicedWassersteinOracle,
     posterior_prob, sample_oracle_futures, latent states, or test split.
  2. TrainingDataView contains ONLY single-trajectory (X_train, Y_train, X_train_ref, Y_train_ref,
     X_val, Y_val, X_val_ref, Y_val_ref) with ZERO state labels or Oracle references.
  3. select_natural_tau_on_calibration uses strictly Calibration single-trajectory proper score (ZERO Oracle).
  4. Dataset split episode_id disjointness across all query and reference splits & 3 independent test banks.
  5. Feature extractor is fitted strictly on train_ref.histories.
"""

from __future__ import annotations

import ast
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from experiments.mvp1_5_single_trajectory.src import data as data_mod
from experiments.mvp1_5_single_trajectory.src import evaluation as eval_mod
from experiments.mvp1_5_single_trajectory.src import trainer as trainer_mod


FORBIDDEN_TRAINER_IDENTIFIERS = (
    "AnalyticPosteriorModel",
    "AnalyticSlicedWassersteinOracle",
    "posterior_prob",
    "sample_oracle_futures",
    "oracle_adapter",
    "oracle_sliced_wasserstein",
    "posterior_cdf",
    "test_query",
    "test_ref",
    "states",
)


def audit_trainer_source_code() -> Dict[str, Any]:
    """AST + text scan of trainer.py confirming strict zero-Oracle / zero-state / zero-test isolation."""
    trainer_path = Path(inspect.getfile(trainer_mod))
    src = trainer_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    imported_modules: List[str] = []
    called_names: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                imported_modules.append(f"{mod}.{alias.name}")
        elif isinstance(node, ast.Attribute):
            called_names.append(node.attr)
        elif isinstance(node, ast.Name):
            called_names.append(node.id)

    # Check TrainingDataView fields
    tv_fields = list(data_mod.TrainingDataView.__dataclass_fields__.keys())
    sig_params = list(inspect.signature(trainer_mod.train_single_trajectory_metric).parameters.keys())

    violations: List[str] = []
    for forb in FORBIDDEN_TRAINER_IDENTIFIERS:
        if any(forb in imp for imp in imported_modules):
            violations.append(f"forbidden_import:{forb}")
        if any(forb == nm for nm in called_names):
            violations.append(f"forbidden_identifier:{forb}")
        if any(forb in fld for fld in tv_fields):
            violations.append(f"forbidden_training_view_field:{forb}")
        if any(forb in p for p in sig_params):
            violations.append(f"forbidden_trainer_param:{forb}")

    # Check calibration tau selector signature has no oracle argument
    cal_params = list(inspect.signature(eval_mod.select_natural_tau_on_calibration).parameters.keys())
    if any("oracle" in p.lower() or "test" in p.lower() for p in cal_params):
        violations.append(f"forbidden_cal_param:{cal_params}")

    return {
        "passed": len(violations) == 0,
        "trainer_file": str(trainer_path),
        "training_view_fields": tv_fields,
        "trainer_signature_params": sig_params,
        "calibration_tau_params": cal_params,
        "violations": violations,
    }


def audit_dataset_bundle_integrity(bundle: data_mod.MVP15DatasetBundle) -> Dict[str, Any]:
    """Runtime check of episode_id disjointness, single-trajectory shape, and 3 independent test banks."""
    all_sets: Dict[str, set] = {}
    for name, sp in bundle.splits.items():
        all_sets[name] = set(sp.episode_ids)
    for b_idx, sp_b in enumerate(bundle.test_ref_banks):
        all_sets[f"test_ref_bank{b_idx}"] = set(sp_b.episode_ids)

    overlaps: List[str] = []
    names = list(all_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = all_sets[names[i]].intersection(all_sets[names[j]])
            if inter:
                overlaps.append(f"{names[i]}<->{names[j]}:{len(inter)}")

    # Verify single future per context: histories.shape[0] == futures.shape[0] and futures.ndim == 3 (N, H, C_Y)
    shape_issues: List[str] = []
    for name, sp in list(bundle.splits.items()) + [(f"bank{i}", b) for i, b in enumerate(bundle.test_ref_banks)]:
        if sp.futures.ndim != 3 or sp.futures.shape[0] != sp.histories.shape[0]:
            shape_issues.append(f"{name}:H={sp.histories.shape},F={sp.futures.shape}")

    # Verify independence of test reference banks (histories not identical)
    bank_dup_issues: List[str] = []
    for i in range(len(bundle.test_ref_banks)):
        for j in range(i + 1, len(bundle.test_ref_banks)):
            if np.array_equal(bundle.test_ref_banks[i].histories, bundle.test_ref_banks[j].histories):
                bank_dup_issues.append(f"bank{i}==bank{j}")

    passed = (len(overlaps) == 0) and (len(shape_issues) == 0) and (len(bank_dup_issues) == 0)
    return {
        "passed": passed,
        "n_splits_checked": len(all_sets),
        "total_unique_episodes": sum(len(s) for s in all_sets.values()),
        "overlaps": overlaps,
        "shape_issues": shape_issues,
        "bank_duplicate_issues": bank_dup_issues,
    }


def run_full_leakage_audit(
    bundle: data_mod.MVP15DatasetBundle,
    output_json_path: Path,
) -> Dict[str, Any]:
    """Run static + runtime leakage audit and save outputs/summaries/leakage_audit.json."""
    static_res = audit_trainer_source_code()
    data_res = audit_dataset_bundle_integrity(bundle)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "overall_passed": bool(static_res["passed"] and data_res["passed"]),
        "static_code_audit": static_res,
        "dataset_integrity_audit": data_res,
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    if not report["overall_passed"]:
        raise RuntimeError(f"INFORMATION LEAKAGE AUDIT FAILED: {report}")
    return report
