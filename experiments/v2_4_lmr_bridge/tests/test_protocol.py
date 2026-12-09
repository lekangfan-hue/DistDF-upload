"""Tests that lock budget nesting and the GARCH left boundary."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.v2_4_lmr_bridge.protocol import allocations, bind_fdg, config, ROOT
from experiments.v2_4_lmr_bridge.boundary import BoundaryFilter


def test_budget_sets():
    cfg = config()
    assert len(allocations(cfg, "p1")) == 11
    assert len(allocations(cfg, "p2")) == 36
    assert set(allocations(cfg, "p1")) <= set(allocations(cfg, "p2"))
    assert not set(cfg["pilot_seeds"]) & set(cfg["formal_seeds"])


def test_constant_variance_suffix_integral_and_terminal_state():
    o = SimpleNamespace(
        D=1, phi=0.55, sqrt_om=np.sqrt(1-0.55**2), garch_omegas=[1.0],
        spec=SimpleNamespace(garch_alphas=[0], garch_betas=[0]),
        stationary_sigma1_samples=[np.ones(32)],
        _draw_stationary_sigma1_1d=lambda state, n_draws, rng: np.ones(n_draws),
    )
    filter_ = BoundaryFilter(o, 48000, 24, "cpu")
    x = np.asarray([[0.3], [-0.4], [0.8]])
    total, terminal, weights = filter_.integrate(x, 0, 61, terminal=True)
    rsq = ((x[1:] - o.phi * x[:-1]) / o.sqrt_om)**2
    analytic = -0.5 * (3 * np.log(2*np.pi) + x[0, 0]**2 + rsq.sum()) - 2*np.log(o.sqrt_om)
    assert total[0] == pytest.approx(analytic, abs=.012)
    assert np.all(terminal == 1)
    np.testing.assert_allclose(weights.sum(-1), 1)


def test_full_window_matches_frozen_garch_and_rs_var_suffix():
    cfg = config()
    bind_fdg(ROOT.parent / "FDG-Net", cfg)
    from experiments.v2_3_finite_sample_geometry.oracle import build
    from v24_fdg_adapter import BridgeContext

    dims = {"anchor_history_length": 64, "future_horizon": 8}
    rng = np.random.default_rng(12)
    g = build("garch", 4, dims)
    x = g.sample_history(2, 5, rng)
    filt = BoundaryFilter(g, 256, 20, "cpu")
    for state in range(g.K):
        expected = g.marginal_log_likelihood_stationary(x, state, return_terminal_weights=True)
        actual = filt.integrate(x, state, 0, terminal=True)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-11)
    rs = build("rs_var", 4, dims)
    samples = rs.sample_history(2, 9000, rng)
    adapter = BridgeContext((1,), rs, samples[0], np.zeros(rs.q), 2)
    chol = rs.chols[2]
    cov = (rs.spec.phis[2] ** 112)*np.eye(4) + (1 - rs.spec.phis[2] ** 112)*(chol@chol.T)
    np.testing.assert_allclose(np.cov(samples[:, -8, :], rowvar=False), cov, atol=.045)
    assert np.isfinite(adapter.log_likelihood(samples[:10, -8:], 2)).all()


def test_gaussian_runner_fixed_and_suffix_protocols():
    cfg = config()
    bind_fdg(ROOT.parent / "FDG-Net", cfg)
    from experiments.v2_4_lmr_bridge.engine import panel
    cfg = cfg | {"M": [16], "R": [8], "independent_history_repeats": 2, "normalization_draws": 8}
    result, record = panel("gaussian", 2060, [(8, 16, 8)], cfg, "cpu")
    assert record["all_references_passed"]
    assert result["d_A_8_16_8"].shape == (2, 5, 28)
    np.testing.assert_array_equal(result["reference_A"], result["reference_B64"])
    assert len(result["triplet_left"]) == 168


def test_distance_and_gap_variance_identities():
    cfg = config()
    bind_fdg(ROOT.parent / "FDG-Net", cfg)
    from experiments.v2_4_lmr_bridge.analysis import auc, cell_metrics, holm
    rng = np.random.default_rng(44)
    distances = rng.uniform(.1, .9, (24, 5, 8))
    truth = rng.uniform(.1, .9, 8)
    left = np.arange(4)
    right = left + 4
    metrics, histories, _ = cell_metrics(distances, truth, left, right, left, np.ones(4, dtype=bool), 10)
    assert metrics["distance_variance"] == pytest.approx(metrics["within_history_variance"] + metrics["between_history_variance"])
    margin = distances[..., right] - distances[..., left]
    independent = distances[..., left].var(1, ddof=1) + distances[..., right].var(1, ddof=1)
    assert margin.var(1, ddof=1).mean() == pytest.approx(independent.mean() - 2*metrics["within_gap_covariance"])
    assert metrics["distance_mse"] == pytest.approx(histories["distance_mse"].mean())
    np.testing.assert_allclose(holm([.01, .06, .02]), [.03, .06, .04])
    assert auc(np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.5, 1.0])) == 1.0
