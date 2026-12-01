#!/usr/bin/env python3
"""Phase 2 helper script: run pytest suite for DCLF-MVP1.2 analytic Oracle."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    cmd = [sys.executable, "-m", "pytest", "experiments/mvp1_2_oracle_validation/tests", "-v"]
    return subprocess.call(cmd, cwd=str(REPO_ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
