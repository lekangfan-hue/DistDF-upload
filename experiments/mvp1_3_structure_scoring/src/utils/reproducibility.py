"""Reproducibility, config loading, logging, and accelerator helpers for DCLF-MVP1.3."""

from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def resolve_device(prefer_gpu: bool = True) -> torch.device:
    """Resolve PyTorch device and initialize CUDA allocator cleanly."""
    if prefer_gpu and torch.cuda.is_available():
        dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        _ = torch.zeros(1, device=dev)
        return dev
    return torch.device("cpu")


def load_mvp1_3_configs(config_dir: Path) -> Dict[str, Any]:
    """Load and merge the four modular MVP-1.3 YAML configuration files."""
    names = [
        ("experiment", "experiment_config.yaml"),
        ("oracle", "oracle_config.yaml"),
        ("scoring", "score_config.yaml"),
        ("metric", "metric_config.yaml"),
    ]
    merged: Dict[str, Any] = {}
    for key, fname in names:
        with open(config_dir / fname, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        merged[key] = data
    return merged


def setup_logger(name: str, log_path: Path) -> logging.Logger:
    """Create stdout + file logger with clean formatting."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger
