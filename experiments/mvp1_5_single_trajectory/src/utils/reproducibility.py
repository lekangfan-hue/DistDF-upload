"""Reproducible configuration, filesystem operations, and seed streams."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
STUDY = Path(__file__).resolve().parents[2]
CONFIG_NAMES = ("data", "split", "metric", "scoring", "fusion", "evaluation")


def load_config() -> dict:
    return {
        name: yaml.safe_load((STUDY / "config" / f"{name}_config.yaml").read_text())
        for name in CONFIG_NAMES
    }


def output_dir(kind: str, profile: str) -> Path:
    path = STUDY / "outputs" / kind / profile
    path.mkdir(parents=True, exist_ok=True)
    return path


def rng_for(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def seed_torch(seed: int) -> None:
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temp.replace(path)
