"""Reproducibility, config loading, device resolution, and logging helpers for DCLF-MVP-1.4."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def resolve_device(prefer_gpu: bool = True) -> torch.device:
    """Resolve compute device cleanly; respects CUDA_VISIBLE_DEVICES."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_mvp1_4_configs(config_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load all five DCLF-MVP-1.4 YAML config files."""
    return {
        "audit": load_yaml(config_dir / "audit_config.yaml"),
        "sampling": load_yaml(config_dir / "sampling_config.yaml"),
        "score_estimation": load_yaml(config_dir / "score_estimation_config.yaml"),
        "fusion": load_yaml(config_dir / "fusion_config.yaml"),
        "evaluation": load_yaml(config_dir / "evaluation_config.yaml"),
    }


def setup_logger(name: str, log_path: Path, level: int = logging.INFO) -> logging.Logger:
    """Create console + file logger without duplicating handlers."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def ensure_mvp1_4_dirs(base_dir: Path) -> None:
    """Ensure all standard output and report directories exist."""
    for rel in (
        "outputs/audit",
        "outputs/samples",
        "outputs/finite_sample",
        "outputs/error_covariance",
        "outputs/fusion",
        "outputs/statistics",
        "outputs/plots",
        "outputs/logs",
        "reports",
    ):
        (base_dir / rel).mkdir(parents=True, exist_ok=True)
