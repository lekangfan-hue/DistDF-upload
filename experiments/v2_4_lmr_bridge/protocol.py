"""Fixed design and provenance checks for the read-only FDG-Net dependency."""
from pathlib import Path
import hashlib
import importlib.util
import itertools
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
STUDY = Path(__file__).resolve().parent
REPORTS = ROOT / "reports" / "V2.4"
DEPENDENCIES = (
    "configs/V2.4/lmr_bridge_design.yaml", "reports/V2.4/V2.4_LMR_BRIDGE_DESIGN.md",
    "reports/V2.4/V2.4_VARIABLE_SEMANTICS.md", "experiments/v2_4_lmr_bridge/adapter.py",
    "experiments/v2_3_finite_sample_geometry/estimation.py",
    "experiments/v2_3_finite_sample_geometry/metrics.py",
    "experiments/v2_3_finite_sample_geometry/oracle.py",
    "fdgnet/v2/oracle/history_state_oracle.py", "fdgnet/v2_2/oracle/garch_posterior.py",
    "fdgnet/v2_2_1/oracle/posterior_sampling.py", "fdgnet/ucogl/distances.py",
)


def config():
    return yaml.safe_load((STUDY / "config.yaml").read_text())


def bind_fdg(path, cfg):
    path = Path(path).resolve()
    git = ["git", "-C", str(path)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([*git, "status", "--porcelain", "--", "fdgnet", *DEPENDENCIES], text=True)
    if commit != cfg["fdg_design"] or dirty.strip():
        raise RuntimeError("Use FDG-Net at the pinned design revision with clean dependency files.")
    if str(path) not in sys.path:
        sys.path.append(str(path))
    spec = importlib.util.spec_from_file_location("v24_fdg_adapter", path / "experiments/v2_4_lmr_bridge/adapter.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return {name: sha(path / name) for name in DEPENDENCIES}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def allocations(cfg, stage):
    l, m, r = (cfg[key] for key in ("L", "M", "R"))
    axes = set(itertools.product(l, [64], [128]))
    axes |= set(itertools.product([16], m, [128]))
    axes |= set(itertools.product([16], [64], r))
    if stage == "p1":
        return sorted(axes)
    return sorted(set(itertools.product(l, m, [128])) | set(itertools.product(l, [64], r))
                  | set(itertools.product([8, 64], [16, 128], [8, 128])))
