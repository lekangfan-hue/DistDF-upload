"""Six compared distance methods and full-reference differentiable Softmax metric training.

Methods:
    1. euclidean:        L2 distance on reference-standardized time features (scaled by 1/sqrt(d_T)).
    2. stft:             L2 distance on reference-standardized STFT log1p magnitudes (scaled by 1/sqrt(d_F)).
    3. concat_euclidean: Combined time + STFT L2 distance sqrt(0.5*d_E^2 + 0.5*d_F^2).
    4. mse_metric:       TwoLevelDiagonalMetric trained with weighted-mean MSE loss.
    5. es_metric:        Identical TwoLevelDiagonalMetric trained with full-reference Energy Score loss.
    6. posterior_oracle: Diagnostic benchmark d_O(X_i, X_j) = MC-SW2(P(Y|X_i), P(Y|X_j)).

Anti-leakage guarantee:
    MSE-Metric and ES-Metric accept ONLY FeatureBundle (histories) and reference/train futures.
    They NEVER receive latent states z, generative parameters, PosteriorOracle, or Test data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.feature_extractor import FeatureBundle
from src.metric_learning import TwoLevelDiagonalMetric
from src.neighborhood import assert_disjoint_episode_ids


def resolve_accelerator(accelerator: str = "auto") -> torch.device:
    if accelerator == "cpu":
        return torch.device("cpu")
    if accelerator == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if accelerator.startswith("cuda") and torch.cuda.is_available():
        return torch.device(accelerator)
    return torch.device("cpu")


def _weighted_sq_dist_np(q: np.ndarray, r: np.ndarray, weights: np.ndarray) -> np.ndarray:
    q64 = np.asarray(q, dtype=np.float64)
    r64 = np.asarray(r, dtype=np.float64)
    w64 = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    qn = (q64 ** 2) @ w64
    rn = (r64 ** 2) @ w64
    cross = (q64 * w64[None, :]) @ r64.T
    return np.maximum(qn[:, None] + rn[None, :] - 2.0 * cross, 0.0)


def compute_method_distance_matrix(
    method: str,
    query_bundle: FeatureBundle,
    ref_bundle: FeatureBundle,
    learned_params: Optional[Dict[str, Any]] = None,
    oracle_dist_matrix: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute pairwise L2-scale distance matrix of shape (N_query, N_ref) for any of the 6 methods."""
    if method == "euclidean":
        d_t = query_bundle.time_features.shape[1]
        sq = _weighted_sq_dist_np(query_bundle.time_features, ref_bundle.time_features, np.full(d_t, 1.0 / d_t))
        return np.sqrt(sq)
    if method == "stft":
        d_f = query_bundle.freq_features.shape[1]
        sq = _weighted_sq_dist_np(query_bundle.freq_features, ref_bundle.freq_features, np.full(d_f, 1.0 / d_f))
        return np.sqrt(sq)
    if method == "concat_euclidean":
        d_t = query_bundle.time_features.shape[1]
        d_f = query_bundle.freq_features.shape[1]
        sq_t = _weighted_sq_dist_np(query_bundle.time_features, ref_bundle.time_features, np.full(d_t, 1.0 / d_t))
        sq_f = _weighted_sq_dist_np(query_bundle.freq_features, ref_bundle.freq_features, np.full(d_f, 1.0 / d_f))
        return np.sqrt(0.5 * sq_t + 0.5 * sq_f)
    if method in ("mse_metric", "es_metric"):
        if learned_params is None:
            raise ValueError(f"learned_params is required for method={method}")
        sq_t = _weighted_sq_dist_np(query_bundle.time_features, ref_bundle.time_features, learned_params["p_t"])
        sq_f = _weighted_sq_dist_np(query_bundle.freq_features, ref_bundle.freq_features, learned_params["p_f"])
        sq = float(learned_params["lambda_t"]) * sq_t + float(learned_params["lambda_f"]) * sq_f
        return np.sqrt(np.maximum(sq, 0.0))
    if method == "posterior_oracle":
        if oracle_dist_matrix is None:
            raise ValueError("oracle_dist_matrix is required for method=posterior_oracle")
        return np.asarray(oracle_dist_matrix, dtype=np.float64)
    raise ValueError(f"Unknown method: {method}")


def compute_full_softmax_weights(
    dist_matrix: np.ndarray,
    tau: float,
    query_episode_ids: Optional[Sequence[str]] = None,
    ref_episode_ids: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Full-reference differentiable Softmax weights a_ij = softmax(-d_ij / tau) and N_eff."""
    assert_disjoint_episode_ids(query_episode_ids, ref_episode_ids)
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau}")
    d = np.asarray(dist_matrix, dtype=np.float64)
    logits = -d / float(tau)
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_v = np.exp(logits)
    weights = exp_v / np.sum(exp_v, axis=1, keepdims=True)
    n_eff = 1.0 / np.maximum(np.sum(weights ** 2, axis=1), 1e-12)
    return weights, n_eff


def compute_hard_topk_weights(
    dist_matrix: np.ndarray,
    k: int,
    tau: float,
    query_episode_ids: Optional[Sequence[str]] = None,
    ref_episode_ids: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Supplementary hard Top-K Softmax weights embedded as full (N_query, N_ref) sparse rows."""
    assert_disjoint_episode_ids(query_episode_ids, ref_episode_ids)
    d = np.asarray(dist_matrix, dtype=np.float64)
    n_q, n_r = d.shape
    k_eff = min(int(k), n_r)
    part = np.argpartition(d, kth=k_eff - 1, axis=1)[:, :k_eff]
    part_d = np.take_along_axis(d, part, axis=1)
    logits = -part_d / float(tau)
    logits = logits - np.max(logits, axis=1, keepdims=True)
    w_k = np.exp(logits)
    w_k = w_k / np.sum(w_k, axis=1, keepdims=True)

    full_w = np.zeros((n_q, n_r), dtype=np.float64)
    rows = np.arange(n_q)[:, None]
    full_w[rows, part] = w_k
    n_eff = 1.0 / np.maximum(np.sum(full_w ** 2, axis=1), 1e-12)
    return full_w, n_eff


def _differentiable_pairwise_l2_dist(
    model: TwoLevelDiagonalMetric,
    q_time: torch.Tensor,
    q_freq: torch.Tensor,
    r_time: torch.Tensor,
    r_freq: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Differentiable L2-scale pairwise distance (B, N_ref) using exact diagonal Mahalanobis weights."""
    lambda_t, lambda_f, p_t, p_f = model.get_weights()

    qt_sq = (q_time ** 2) @ p_t
    rt_sq = (r_time ** 2) @ p_t
    d_t_sq = torch.clamp(qt_sq[:, None] + rt_sq[None, :] - 2.0 * (q_time * p_t) @ r_time.T, min=0.0)

    qf_sq = (q_freq ** 2) @ p_f
    rf_sq = (r_freq ** 2) @ p_f
    d_f_sq = torch.clamp(qf_sq[:, None] + rf_sq[None, :] - 2.0 * (q_freq * p_f) @ r_freq.T, min=0.0)

    sq = lambda_t * d_t_sq + lambda_f * d_f_sq
    return torch.sqrt(sq + eps)


def precompute_future_distance_matrices(
    query_futures: np.ndarray,
    ref_futures: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute ||Y_q - Y_r||_2 and ||Y_r - Y_r'||_2 on device for exact O(B * N_ref^2) Energy Score."""
    qf = torch.tensor(query_futures.reshape(query_futures.shape[0], -1), dtype=torch.float32, device=device)
    rf = torch.tensor(ref_futures.reshape(ref_futures.shape[0], -1), dtype=torch.float32, device=device)
    d_qr = torch.cdist(qf, rf, p=2)
    m_rr = torch.cdist(rf, rf, p=2)
    return d_qr, m_rr


def full_ref_energy_score_torch(
    weights: torch.Tensor,
    d_qr: torch.Tensor,
    m_rr: torch.Tensor,
) -> torch.Tensor:
    """Exact full-reference Energy Score ES(P_i, Y_i) for batch weights (B, N_ref)."""
    term1 = torch.sum(weights * d_qr, dim=1)
    term2 = 0.5 * torch.sum((weights @ m_rr) * weights, dim=1)
    return term1 - term2


@dataclass
class LearnedMetricOutput:
    """Trained metric parameters, training curve, and convergence diagnostics."""

    objective: str
    params: Dict[str, Any]
    num_parameters: int
    best_epoch: int
    best_val_loss: float
    best_val_tau_during_train: float
    history: List[Dict[str, float]]
    device_used: str


def train_diagonal_metric(
    objective: str,
    ref_bundle: FeatureBundle,
    ref_futures: np.ndarray,
    train_bundle: FeatureBundle,
    train_futures: np.ndarray,
    val_bundle: FeatureBundle,
    val_futures: np.ndarray,
    train_cfg: Dict[str, Any],
    seed: int,
    accelerator: str = "auto",
    ref_episode_ids: Optional[Sequence[str]] = None,
    train_episode_ids: Optional[Sequence[str]] = None,
    val_episode_ids: Optional[Sequence[str]] = None,
) -> LearnedMetricOutput:
    """Train TwoLevelDiagonalMetric using either 'mse' or 'es' objective with full-reference Softmax.

    Both MSE-Metric and ES-Metric share identical:
        - Feature representation (time + STFT)
        - Model class & parameter count (TwoLevelDiagonalMetric)
        - Optimizer (AdamW), lr, weight_decay, batch_size, max_epochs, patience
        - Multi-temperature training grid
        - Strictly NO access to latent states z, Oracle, or Test data.
    """
    if objective not in ("mse", "es"):
        raise ValueError(f"objective must be 'mse' or 'es', got {objective}")

    assert_disjoint_episode_ids(train_episode_ids, ref_episode_ids)
    assert_disjoint_episode_ids(val_episode_ids, ref_episode_ids)
    assert_disjoint_episode_ids(train_episode_ids, val_episode_ids)

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np_rng = np.random.default_rng(int(seed) + 1337)

    device = resolve_accelerator(accelerator)
    d_time = ref_bundle.time_features.shape[1]
    d_freq = ref_bundle.freq_features.shape[1]
    model = TwoLevelDiagonalMetric(d_time=d_time, d_freq=d_freq).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    r_time = torch.tensor(ref_bundle.time_features, dtype=torch.float32, device=device)
    r_freq = torch.tensor(ref_bundle.freq_features, dtype=torch.float32, device=device)
    r_fut = torch.tensor(ref_futures.reshape(ref_futures.shape[0], -1), dtype=torch.float32, device=device)

    tr_time = torch.tensor(train_bundle.time_features, dtype=torch.float32, device=device)
    tr_freq = torch.tensor(train_bundle.freq_features, dtype=torch.float32, device=device)
    tr_fut = torch.tensor(train_futures.reshape(train_futures.shape[0], -1), dtype=torch.float32, device=device)

    va_time = torch.tensor(val_bundle.time_features, dtype=torch.float32, device=device)
    va_freq = torch.tensor(val_bundle.freq_features, dtype=torch.float32, device=device)
    va_fut = torch.tensor(val_futures.reshape(val_futures.shape[0], -1), dtype=torch.float32, device=device)

    # Precompute future distance matrices for exact Energy Score
    d_tr_ref, m_ref_ref = precompute_future_distance_matrices(train_futures, ref_futures, device)
    d_va_ref, _ = precompute_future_distance_matrices(val_futures, ref_futures, device)

    max_epochs = int(train_cfg.get("max_epochs", 300))
    patience = int(train_cfg.get("patience", 30))
    min_delta = float(train_cfg.get("min_delta", 1e-5))
    batch_size = int(train_cfg.get("batch_size", 64))
    lr = float(train_cfg.get("learning_rate", 0.001))
    wd = float(train_cfg.get("weight_decay", 0.0001))
    grad_clip = float(train_cfg.get("grad_clip_norm", 5.0))
    reg_lambda = float(train_cfg.get("reg_lambda", 0.002))
    group_reg_weight = float(train_cfg.get("group_reg_weight", 0.10))
    train_taus = [float(t) for t in train_cfg.get("train_temperatures", [0.1, 0.2, 0.4])]
    val_taus = [float(t) for t in train_cfg.get("tau_candidates", [0.05, 0.1, 0.2, 0.4, 0.8, 1.6])]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    @torch.no_grad()
    def eval_validation() -> Tuple[float, float, float]:
        val_dists = _differentiable_pairwise_l2_dist(model, va_time, va_freq, r_time, r_freq)
        best_v = float("inf")
        best_t = val_taus[0]
        best_neff = 0.0
        for tau in val_taus:
            w = F.softmax(-val_dists / tau, dim=1)
            if objective == "mse":
                pred = w @ r_fut
                val_score = float(torch.mean(torch.sum((pred - va_fut) ** 2, dim=1)).item())
            else:
                val_score = float(full_ref_energy_score_torch(w, d_va_ref, m_ref_ref).mean().item())
            if val_score < best_v:
                best_v = val_score
                best_t = tau
                best_neff = float((1.0 / torch.clamp(torch.sum(w ** 2, dim=1), min=1e-12)).mean().item())
        return best_v, best_t, best_neff

    best_val_loss, best_val_tau, init_neff = eval_validation()
    best_epoch = 0
    best_params = model.export_numpy_params()
    no_improve = 0

    history: List[Dict[str, float]] = [
        {
            "epoch": 0,
            "train_loss": float("nan"),
            "val_loss": best_val_loss,
            "val_tau": best_val_tau,
            "val_neff": init_neff,
            "lambda_t": best_params["lambda_t"],
            "lambda_f": best_params["lambda_f"],
        }
    ]

    n_train = tr_time.shape[0]
    for epoch in range(1, max_epochs + 1):
        perm = np_rng.permutation(n_train)
        batch_losses = []
        for start in range(0, n_train, batch_size):
            idx = torch.tensor(perm[start : start + batch_size], dtype=torch.long, device=device)
            optimizer.zero_grad()

            dists = _differentiable_pairwise_l2_dist(model, tr_time[idx], tr_freq[idx], r_time, r_freq)
            loss_data = torch.tensor(0.0, dtype=torch.float32, device=device)
            for tau in train_taus:
                w = F.softmax(-dists / tau, dim=1)
                if objective == "mse":
                    pred = w @ r_fut
                    loss_data = loss_data + torch.mean(torch.sum((pred - tr_fut[idx]) ** 2, dim=1))
                else:
                    loss_data = loss_data + full_ref_energy_score_torch(w, d_tr_ref[idx], m_ref_ref).mean()
            loss_data = loss_data / float(len(train_taus))

            reg = model.regularization_loss(group_reg_weight=group_reg_weight)
            loss = loss_data + reg_lambda * reg
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            batch_losses.append(float(loss.item()))

        val_loss, val_tau, val_neff = eval_validation()
        cur_p = model.export_numpy_params()
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(batch_losses)),
                "val_loss": val_loss,
                "val_tau": val_tau,
                "val_neff": val_neff,
                "lambda_t": cur_p["lambda_t"],
                "lambda_f": cur_p["lambda_f"],
            }
        )

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_val_tau = val_tau
            best_epoch = epoch
            best_params = cur_p
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    return LearnedMetricOutput(
        objective=objective,
        params=best_params,
        num_parameters=n_params,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_tau_during_train=best_val_tau,
        history=history,
        device_used=str(device),
    )


def select_best_tau_on_validation(
    val_dist_matrix: np.ndarray,
    val_futures: np.ndarray,
    ref_futures: np.ndarray,
    tau_candidates: Sequence[float],
    device: torch.device,
    val_episode_ids: Optional[Sequence[str]] = None,
    ref_episode_ids: Optional[Sequence[str]] = None,
    hard_topk: Optional[int] = None,
) -> Tuple[float, Dict[float, float]]:
    """Select temperature tau minimizing Validation Energy Score (strictly no Test leakage)."""
    assert_disjoint_episode_ids(val_episode_ids, ref_episode_ids)
    d_vr, m_rr = precompute_future_distance_matrices(val_futures, ref_futures, device)
    scores: Dict[float, float] = {}
    best_tau = float(tau_candidates[0])
    best_score = float("inf")

    with torch.no_grad():
        for tau in tau_candidates:
            tau_f = float(tau)
            if hard_topk is None:
                w_np, _ = compute_full_softmax_weights(val_dist_matrix, tau=tau_f)
            else:
                w_np, _ = compute_hard_topk_weights(val_dist_matrix, k=hard_topk, tau=tau_f)
            w_t = torch.tensor(w_np, dtype=torch.float32, device=device)
            es_val = float(full_ref_energy_score_torch(w_t, d_vr, m_rr).mean().item())
            scores[tau_f] = es_val
            if es_val < best_score:
                best_score = es_val
                best_tau = tau_f

    return best_tau, scores
