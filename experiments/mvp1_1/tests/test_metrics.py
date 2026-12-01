"""Unit tests for distribution metrics, Energy Score, Variogram Score, gradients, and Holm correction."""

from __future__ import annotations

import numpy as np
import torch

from src.evaluation_metrics import exact_weighted_1d_w2_sq
from src.metric_learning import TwoLevelDiagonalMetric
from src.oracle_distribution import sample_unit_projections
from experiments.mvp1_1.src.distribution_metrics import (
    compute_oracle_distance_alignment,
    compute_posterior_sw2_batch,
    compute_test_energy_score,
    compute_variogram_score,
)
from experiments.mvp1_1.src.metric_methods import _differentiable_pairwise_l2_dist
from experiments.mvp1_1.src.statistical_tests import holm_bonferroni_correction


def test_energy_score_matches_bruteforce_and_is_proper():
    rng = np.random.default_rng(11)
    ref = rng.standard_normal((40, 8, 2)).astype(np.float32)
    test = rng.standard_normal((12, 8, 2)).astype(np.float32)
    w = rng.dirichlet(np.ones(40), size=12)

    es_fast = compute_test_energy_score(w, ref, test, device=torch.device("cpu"))
    # Brute-force reference for query 0
    rf = ref.reshape(40, -1).astype(np.float64)
    tf0 = test[0].reshape(-1).astype(np.float64)
    t1 = np.sum(w[0] * np.linalg.norm(rf - tf0[None, :], axis=1))
    pair = np.linalg.norm(rf[:, None, :] - rf[None, :, :], axis=2)
    t2 = 0.5 * float(w[0] @ pair @ w[0])
    assert abs(es_fast[0] - (t1 - t2)) < 1e-4

    # Strict propriety: matching N(0,I) beats shifted N(2,I)
    ref_good = rng.standard_normal((150, 8, 2)).astype(np.float32)
    ref_bad = ref_good + 2.0
    y_true = rng.standard_normal((100, 8, 2)).astype(np.float32)
    w_u = np.full((100, 150), 1.0 / 150.0)
    assert compute_test_energy_score(w_u, ref_good, y_true, torch.device("cpu")).mean() < compute_test_energy_score(
        w_u, ref_bad, y_true, torch.device("cpu")
    ).mean()


def test_variogram_score_distinguishes_ar1_correlation():
    rng = np.random.default_rng(22)
    H, C = 32, 2

    def sample_ar1(n, rho):
        idx = np.arange(H)
        chol = np.linalg.cholesky(rho ** np.abs(idx[:, None] - idx[None, :]))
        z = rng.standard_normal((n, C, H))
        return np.einsum("ij,ncj->nic", chol, z).astype(np.float32)

    y_pos = sample_ar1(200, 0.7)
    ref_pos = sample_ar1(150, 0.7)
    ref_neg = sample_ar1(150, -0.7)
    w_u = np.full((200, 150), 1.0 / 150.0)

    vs_match = compute_variogram_score(w_u, ref_pos, y_pos, p=0.5, lags=[1, 2, 4, 8, 16]).mean()
    vs_mismatch = compute_variogram_score(w_u, ref_neg, y_pos, p=0.5, lags=[1, 2, 4, 8, 16]).mean()
    assert vs_match < 0.85 * vs_mismatch

    vs_match_l1 = compute_variogram_score(w_u, ref_pos, y_pos, p=0.5, lags=[1]).mean()
    vs_mismatch_l1 = compute_variogram_score(w_u, ref_neg, y_pos, p=0.5, lags=[1]).mean()
    assert vs_match_l1 < 0.55 * vs_mismatch_l1


def test_posterior_sw2_near_zero_for_identical_distributions_and_matches_exact_1d():
    rng = np.random.default_rng(33)
    ref = rng.standard_normal((200, 4, 2)).astype(np.float32)
    w = np.full((2, 200), 1.0 / 200.0)
    # Identical samples -> SW2 very close to 0
    post = np.repeat(ref[None, :, :, :], 2, axis=0)
    proj = sample_unit_projections(16, 8, rng)
    sw2, sw2_sq = compute_posterior_sw2_batch(w, ref, post, proj, quantile_grid_points=256, device=torch.device("cpu"))
    assert np.all(sw2 < 0.05)
    assert np.allclose(sw2 ** 2, sw2_sq, atol=1e-10)

    # Compare single-projection non-uniform weighted 1D W2^2 against exact analytical reference
    w_nonu = rng.dirichlet(np.ones(200), size=1)
    p1 = proj[:1]
    _, sw2_sq_1 = compute_posterior_sw2_batch(w_nonu, ref, post[:1], p1, quantile_grid_points=512, device=torch.device("cpu"))
    x_proj = ref.reshape(200, -1) @ p1[0]
    exact = exact_weighted_1d_w2_sq(x_proj, w_nonu[0], x_proj, np.full(200, 1.0 / 200.0))
    assert abs(sw2_sq_1[0] - exact) < 0.015


def test_differentiable_l2_distance_gradients_match_bruteforce():
    torch.manual_seed(0)
    q_t = torch.randn(5, 16)
    q_f = torch.randn(5, 20)
    r_t = torch.randn(9, 16)
    r_f = torch.randn(9, 20)

    m1 = TwoLevelDiagonalMetric(16, 20)
    m2 = TwoLevelDiagonalMetric(16, 20)
    with torch.no_grad():
        m1.group_logit.fill_(0.3)
        m1.alpha_t.copy_(torch.randn(16))
        m1.alpha_f.copy_(torch.randn(20))
        m2.load_state_dict(m1.state_dict())

    d1 = _differentiable_pairwise_l2_dist(m1, q_t, q_f, r_t, r_f, eps=1e-8)
    d1.sum().backward()

    lam_t, lam_f, pt, pf = m2.get_weights()
    dt = torch.sum(((q_t[:, None, :] - r_t[None, :, :]) ** 2) * pt[None, None, :], dim=-1)
    df = torch.sum(((q_f[:, None, :] - r_f[None, :, :]) ** 2) * pf[None, None, :], dim=-1)
    d2 = torch.sqrt(lam_t * dt + lam_f * df + 1e-8)
    d2.sum().backward()

    assert torch.allclose(d1, d2, atol=1e-5)
    assert torch.allclose(m1.group_logit.grad, m2.group_logit.grad, atol=1e-4)
    assert torch.allclose(m1.alpha_t.grad, m2.alpha_t.grad, atol=1e-4)
    assert torch.allclose(m1.alpha_f.grad, m2.alpha_f.grad, atol=1e-4)


def test_holm_bonferroni_and_oracle_alignment():
    adj = holm_bonferroni_correction([0.001, 0.04, 0.02, 0.50])
    assert np.allclose(adj, [0.004, 0.08, 0.06, 0.50], atol=1e-12)

    d_orc = np.arange(100, dtype=float).reshape(2, 50)
    al = compute_oracle_distance_alignment(d_orc, d_orc, recall_k=10)
    assert np.allclose(al["spearman"], 1.0, atol=1e-10)
    assert np.allclose(al["topk_recall"], 1.0, atol=1e-10)
    assert np.allclose(al["topk_jaccard"], 1.0, atol=1e-10)
