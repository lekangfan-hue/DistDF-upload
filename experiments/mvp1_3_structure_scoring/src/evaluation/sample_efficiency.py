"""Phase 5 Sample Efficiency evaluation across Reference library sizes N_ref in {150, 300, 600, 1200}."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

from experiments.mvp1_1.src.feature_extractor import MVP11FeatureExtractor
from experiments.mvp1_3_structure_scoring.src.evaluation.distribution_evaluation import (
    evaluate_local_distribution_suite,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.local_distribution import (
    compute_full_softmax_weights,
    select_best_tau_on_validation,
)
from experiments.mvp1_3_structure_scoring.src.evaluation.neighbor_evaluation import (
    compute_full_alignment_suite,
)
from experiments.mvp1_3_structure_scoring.src.metric.metric_evaluation import (
    compute_mvp1_3_distance_matrix,
)
from experiments.mvp1_3_structure_scoring.src.oracle.oracle_distribution import (
    MVP11Split,
)


def sample_extra_reference_pool(
    gen,
    base_ref: MVP11Split,
    target_max_ref: int,
    seed: int,
) -> MVP11Split:
    """Extend base Reference split (600) up to target_max_ref (1200) with disjoint independent draws."""
    cur_n = len(base_ref)
    if target_max_ref <= cur_n:
        return base_ref
    extra_n = int(target_max_ref) - cur_n
    rng = np.random.default_rng(int(seed) + 77777)
    extra_states = np.repeat(np.arange(gen.n_states, dtype=np.int64), extra_n // gen.n_states)
    if len(extra_states) < extra_n:
        extra_states = np.concatenate(
            [extra_states, rng.integers(0, gen.n_states, size=extra_n - len(extra_states))]
        )
    rng.shuffle(extra_states)
    extra_hist = gen.history_model.sample_histories(extra_states, rng)
    extra_fut = gen.sample_futures_given_states(extra_states, rng)
    extra_ids = [f"ref_ext_{seed}_{i}" for i in range(extra_n)]

    return MVP11Split(
        split_name="reference_extended",
        histories=np.concatenate([base_ref.histories, extra_hist], axis=0),
        futures=np.concatenate([base_ref.futures, extra_fut], axis=0),
        states=np.concatenate([base_ref.states, extra_states], axis=0),
        episode_ids=list(base_ref.episode_ids) + extra_ids,
    )
