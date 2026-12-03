"""SHA256 hashing and Git provenance utilities for DCLF-MVP-1.4."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dict(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def collect_tree_hashes(root: Path, rel_base: Path, patterns: Iterable[str]) -> Dict[str, str]:
    found: List[Path] = []
    for pat in patterns:
        found.extend(root.glob(pat))
    unique_files = sorted({p for p in found if p.is_file()})
    out: Dict[str, str] = {}
    for p in unique_files:
        key = str(p.relative_to(rel_base)) if p.is_relative_to(rel_base) else str(p)
        out[key] = sha256_file(p)
    return out


def run_git_cmd(repo_root: Path, args: List[str]) -> str:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()
    except Exception as exc:
        return f"GIT_ERROR: {exc}"
