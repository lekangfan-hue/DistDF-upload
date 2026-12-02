"""Hashing and Git provenance utilities for DCLF-MVP1.3."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Dict, List


def sha256_file(path: Path) -> str:
    """Compute SHA256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dict(payload: Dict) -> str:
    """Deterministic SHA256 digest of a JSON-serializable dictionary."""
    import json

    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_git_cmd(repo_root: Path, args: List[str]) -> str:
    """Run a read-only git command and return stripped stdout."""
    try:
        out = subprocess.check_output(
            ["git", *args], cwd=repo_root, stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "UNKNOWN"


def collect_tree_hashes(root: Path, repo_root: Path, patterns: List[str]) -> Dict[str, str]:
    """Collect sorted relative-path -> SHA256 dictionary for files matching patterns."""
    hashes: Dict[str, str] = {}
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            if p.is_file():
                hashes[str(p.relative_to(repo_root))] = sha256_file(p)
    return hashes
