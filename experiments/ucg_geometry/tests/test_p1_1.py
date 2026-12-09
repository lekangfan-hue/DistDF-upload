"""P1.1 numerical, isolation and resampling tests."""
import numpy as np
import pytest
import torch

from experiments.ucg_geometry.src.p11_estimators import ObservedBank, bank_counts, distances, empirical_quantiles, trajectory_draws
from experiments.ucg_geometry.src.p11_metrics import assess, probability
from experiments.ucg_geometry.src.p11_simulation import partition, roles, simulate_futures
from experiments.ucg_geometry.src.p11_statistics import CrossedBootstrap


def test_quantile_distance_and_shared_trajectory_rows():
    projected = np.array([[[0., 0.], [1., 3.], [2., 6.]], [[2., 2.], [3., 5.], [4., 8.]]])
    q = empirical_quantiles(projected, np.array([0.25, 0.5, 0.75]))
    assert distances(q, 1).item() == pytest.approx(2.0)
    resampled = trajectory_draws(projected, 12, np.random.default_rng(8), True)
    np.testing.assert_allclose(resampled[:, 0, :, 1], 3 * resampled[:, 0, :, 0])
    assert trajectory_draws(projected, 8, np.random.default_rng(8), False).shape == (8, 2, 1, 2)


def test_independent_future_clouds_preserve_fixed_evidence():
    class History:
        def posterior_prob(self, evidence):
            return np.tile([0.4, 0.6], (len(evidence), 1))
    class Generator:
        def sample_futures_given_states(self, states, rng):
            return (states + rng.normal(size=len(states))).reshape(-1, 1, 1)
    class Factory:
        history = History()
        def generator(self, regime, extrapolate):
            return Generator()
        def history_offset(self, regime):
            return 0
    class TestOracle:
        factory = Factory()
        directions = np.ones((1, 1))
    evidence = np.ones((2, 1, 1))
    a = simulate_futures(TestOracle(), evidence, "A", False, 4, 8, np.random.default_rng(2))
    b = simulate_futures(TestOracle(), evidence, "A", False, 4, 8, np.random.default_rng(3))
    assert a.shape == (4, 2, 8, 1)
    assert not np.array_equal(a, b) and not np.array_equal(a[0], a[1])
    np.testing.assert_array_equal(evidence, np.ones((2, 1, 1)))


def test_reference_rosters_and_split_reject_leaks():
    records = {}
    for split, identifiers in (("train", np.arange(12)), ("validation", np.arange(12, 24))):
        records[f"{split}_ids"] = identifiers
        records[f"{split}_history"] = np.zeros((12, 2, 1))
        records[f"{split}_future"] = np.zeros((12, 2, 1))
    for split in ("single_test", "mixed_test", "extrapolation_test"):
        records[f"{split}_ids"] = np.arange(100, 102)
    _, _, ids = partition(records, {"donor_bank_size": 4}, 3, 1)
    assert ids.shape == (3, 2, 4) and np.unique(ids).size == 24
    records["single_test_ids"] = np.array([6])
    with pytest.raises(ValueError, match="overlapping"):
        partition(records, {"donor_bank_size": 4}, 3, 1)
    query, banks = roles(20, 19, 4, 3, 5, 0)
    assert len(set(np.concatenate([query, banks.ravel()]))) == 19


def test_bank_resampling_and_fixed_bandwidth():
    torch.set_num_threads(2)
    counts = dict(bank_counts(16, 8, 4, np.random.default_rng(5)))
    np.testing.assert_array_equal(counts["Bootstrap"].sum(1), 16)
    np.testing.assert_array_equal(counts["Subsampling"].sum(1), 8)
    np.testing.assert_array_equal(counts["Ensemble"].sum(0), 1)
    projected = np.linspace(0.0, 1.0, 16).reshape(-1, 1)
    bank = ObservedBank(np.array([[0.1], [0.2]]), projected, projected, 8)
    estimate = bank.quantiles(np.ones((1, 16), dtype=int), np.array([0.1, 0.5, 0.9]))
    assert estimate.shape == (1, 2, 1, 3)
    assert np.all(np.diff(estimate, axis=-1) >= 0)


def test_order_probability_orientation_and_two_evaluation_targets():
    truth = np.array([[1.0, 2.0, 4.0]])
    independent = truth[..., ::-1][None, None]
    table = {"point": truth[None], "heldout": independent}
    table.update({method: np.repeat(truth[None, None], 4, axis=1)
                  for method in ("Bootstrap", "Subsampling", "Ensemble")})
    assert probability(np.zeros((1, 6, 1))).item() == 0.5
    rows = assess(table, truth, truth, 3, [0.025, 0.10], 10, 0.9)
    all_boot = {r["target"]: r for r in rows if r["kind"] == "ranking" and r["method"] == "Bootstrap" and r["gap"] == "All"}
    assert all_boot["Oracle"]["accuracy"] == 1
    assert all_boot["Independent repeat"]["accuracy"] == 0
    assert all_boot["Oracle"]["brier"] < all_boot["Independent repeat"]["brier"]


def test_crossed_bootstrap_uses_same_queries_in_every_bank():
    bootstrap = CrossedBootstrap(2, 2, 3, 1, 50, np.random.default_rng(7))
    identical = np.broadcast_to([1.0, 2.0, 9.0], (2, 2, 3))[..., None]
    point, draws = bootstrap.means(identical)
    expected = (bootstrap.queries @ np.array([1., 2., 9.]) / 3).mean(axis=1)
    assert point.item() == pytest.approx(4)
    np.testing.assert_allclose(draws[:, 0], expected)
