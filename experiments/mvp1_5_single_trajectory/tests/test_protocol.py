"""Mathematical, generator, and data-boundary regression checks."""
import inspect

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import t
import torch

from experiments.mvp1_5_single_trajectory.src.data.dataset_splitter import Observations, assert_disjoint
from experiments.mvp1_5_single_trajectory.src.data.mixed_regime_generator import RegimeFactory
from experiments.mvp1_5_single_trajectory.src.distribution.adaptive_fusion import bounded_weights
from experiments.mvp1_5_single_trajectory.src.distribution.energy_score import energy_score, pair_distances
from experiments.mvp1_5_single_trajectory.src.distribution.ess_controller import effective_sample_size, matched_weights
from experiments.mvp1_5_single_trajectory.src.distribution.variogram_score import pair_spec, variogram_error, variogram_features
from experiments.mvp1_5_single_trajectory.src.evaluation.local_sw2 import SortedReference
from experiments.mvp1_5_single_trajectory.src.evaluation.oracle_evaluation import AnalyticOracle, folded_student_t_mean
from experiments.mvp1_5_single_trajectory.src.evaluation.predictive_scores import marginal_crps
from experiments.mvp1_5_single_trajectory.src.metric.adaptive_metric import gate_features
from experiments.mvp1_5_single_trajectory.src.training import train_metric
from experiments.mvp1_5_single_trajectory.src.training.cross_fitting import make_folds
from experiments.mvp1_5_single_trajectory.src.training.train_adaptive_gate import shuffled_weights
from experiments.mvp1_5_single_trajectory.src.utils.reproducibility import load_config


def test_energy_and_marginal_crps_match_analytic_two_atom_example():
    reference = torch.tensor([[0.0], [2.0]])
    observed = torch.tensor([[0.0]])
    weights = torch.tensor([[0.25, 0.75]])
    score = energy_score(weights, pair_distances(observed, reference), pair_distances(reference, reference))
    assert score.item() == pytest.approx(1.125)
    empirical = SortedReference.from_values(reference)
    masses, cdf = empirical.cumulative(weights)
    assert marginal_crps(empirical, observed, masses, cdf).item() == pytest.approx(1.125)


@pytest.mark.parametrize("target", [20, 50, 100])
def test_matched_ess_and_nonzero_distance_gradient(target):
    distance = torch.linspace(0, 7, 128, requires_grad=True).reshape(1, -1)
    weights = matched_weights(distance, target)
    assert effective_sample_size(weights).item() == pytest.approx(target, abs=0.01)
    assert weights.sum().item() == pytest.approx(1.0)
    grad, = torch.autograd.grad(weights[0, 0], distance)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_tied_reference_ess_and_uniform_limit():
    distance = torch.tensor([[0.0, 0.0, 1.0, 2.0]])
    assert matched_weights(distance, 1).tolist() == [[0.5, 0.5, 0.0, 0.0]]
    assert matched_weights(distance, 4).tolist() == [[0.25] * 4]


def test_exact_cross_fit_and_trajectory_contract():
    ids = np.arange(100, 207)
    folds = make_folds(ids, 2036)
    assert len(folds) == 5
    assert np.array_equal(np.sort(np.concatenate([ids[fold.query] for fold in folds])), ids)
    for fold in folds:
        assert len(fold.query) + len(fold.reference) == len(ids)
        assert_disjoint(ids[fold.query], ids[fold.reference])
    with pytest.raises(ValueError):
        assert_disjoint(ids[:2], ids[1:3])
    with pytest.raises(ValueError):
        Observations(ids, np.zeros((len(ids), 32, 4)), np.zeros((len(ids), 2, 32, 4)))


def test_training_api_does_not_receive_test_or_oracle_fields():
    assert list(inspect.signature(train_metric.train_models).parameters) == [
        "train", "validation", "seed", "profile", "config", "device",
    ]
    assert "oracle_evaluation" not in inspect.getsource(train_metric)
    assert set(Observations.__dataclass_fields__) == {"ids", "history", "future"}
    assert list(inspect.signature(gate_features).parameters) == ["history"]


def test_gate_bound_and_shuffle_preserves_multiset():
    logits = torch.linspace(-20, 20, 200, requires_grad=True)
    original = bounded_weights(logits, 0.2)
    assert torch.all((0.2 <= original) & (original <= 0.8))
    assert torch.autograd.grad(original.sum(), logits)[0].abs().sum() > 0
    shuffled, order = shuffled_weights(original, 2036)
    assert not np.array_equal(order, np.arange(len(order)))
    assert torch.equal(original.sort().values, shuffled.sort().values)


def test_variogram_computes_weighted_moment_of_observed_trajectory():
    config = load_config()
    spec = pair_spec(config["scoring"], 32, 4)
    identical = torch.arange(128, dtype=torch.float32)[None]
    features = variogram_features(identical, spec)
    assert spec.weights.sum() == pytest.approx(1)
    assert variogram_error(torch.ones((1, 1)), features, features, torch.tensor(spec.weights)).item() == 0


def test_mixed_distribution_and_extrapolation():
    factory = RegimeFactory.build(load_config()["data"])
    mixed, extrapolated = factory.generator("ABCD"), factory.generator("ABCD", True)
    assert np.array_equal(mixed.component_means, factory.pure["A"].component_means)
    np.testing.assert_allclose(np.diagonal(mixed.component_covs, axis1=1, axis2=2),
                               np.broadcast_to((factory.pure["B"].sigmas ** 2)[:, None], (5, 128)))
    assert np.linalg.eigvalsh(mixed.component_covs).min() > 0
    assert abs(extrapolated.rhos[-1]) > max(abs(mixed.rhos))
    rng = np.random.default_rng(3)
    assert mixed.sample_futures_given_states(np.arange(5), rng).shape == (5, 32, 4)
    for df in (3, 5, 8):
        expected = quad(lambda value: abs(0.4 + 1.2 * value) * t.pdf(value, df), -np.inf, np.inf)[0]
        assert folded_student_t_mean(0.4, 1.2, df) == pytest.approx(expected, abs=2e-7)


def test_projected_oracle_inverts_shifted_student_mixture():
    config = load_config()
    shape, score = (32, 4), config["scoring"]
    oracle = AnalyticOracle(
        config["data"], config["evaluation"], "pilot", 2036, pair_spec(score, *shape),
        pair_spec(score, *shape, cross=True), score["tail_levels"], torch.device("cpu"),
    )
    factory = oracle.factory
    histories = factory.history.sample_histories(np.array([0, 4]), np.random.default_rng(1))
    targets = oracle.targets(histories + factory.history_offset("ABCD"), np.array(["ABCD", "ABCD"]))
    assert targets.cdf_residual < config["evaluation"]["oracle_cdf_tolerance"]
    assert torch.all(torch.diff(targets.projected, dim=-1) >= 0)
    assert torch.all(targets.temporal_moments > 0)
