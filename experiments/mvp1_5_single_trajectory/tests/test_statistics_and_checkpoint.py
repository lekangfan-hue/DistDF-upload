"""Regression tests for seed-level inference and restored initial checkpoints."""
import pandas as pd
import pytest
import torch

from experiments.mvp1_5_single_trajectory.src.training.validation import ValidationCheckpoint
from experiments.mvp1_5_single_trajectory.src.utils.statistical_tests import paired


def test_paired_statistics_use_seed_signs_and_match_context_ids():
    baseline = pd.DataFrame({
        "seed": [1, 1, 2, 2, 3, 3], "id": [10, 11, 20, 21, 30, 31],
        "split": ["mixed_test"] * 6, "local_sw2": [2.0] * 6,
    })
    improved = baseline.assign(local_sw2=[1.0] * 6)
    effect = paired(improved, baseline, "local_sw2", 100, 0.95, 42)
    assert (effect["difference"], effect["ci_low"], effect["ci_high"]) == (-1.0, -1.0, -1.0)
    assert effect["permutation_p"] == pytest.approx(0.25)
    assert effect["n_seeds"] == 3
    with pytest.raises(ValueError):
        paired(improved.iloc[:-1], baseline, "local_sw2", 100, 0.95, 42)


def test_validation_can_keep_initial_epoch():
    model = torch.nn.Linear(1, 1, bias=False)
    initial = model.weight.detach().clone()
    tracker = ValidationCheckpoint(1e-5)
    scores = torch.tensor([0.25, 0.5])
    _, improved = tracker.observe(model, 0, scores, scores, (1.0, 1.0))
    assert improved
    with torch.no_grad():
        model.weight.add_(1)
    _, improved = tracker.observe(model, 1, scores + 0.1, scores, (1.0, 1.0))
    assert not improved and tracker.epoch == 0
    assert torch.equal(tracker.state["weight"], initial)
