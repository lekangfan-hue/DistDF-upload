"""Neighbor ranking & set-overlap alignment metrics against Analytic Posterior Oracle."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from experiments.mvp1_2_oracle_validation.src.distance_alignment import (
    compute_distance_spearman,
    compute_full_alignment_suite,
    compute_topk_jaccard,
    compute_topk_recall,
)

__all__ = [
    "compute_distance_spearman",
    "compute_topk_recall",
    "compute_topk_jaccard",
    "compute_full_alignment_suite",
]
