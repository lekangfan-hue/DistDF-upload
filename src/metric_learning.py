"""PyTorch future-score (Energy Score) driven two-level diagonal Mahalanobis metric learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.feature_extractor import FeatureBundle
from src.neighborhood import assert_disjoint_episode_ids


class TwoLevelDiagonalMetric(nn.Module):
    """Two-level non-negative diagonal Mahalanobis distance on [F_time; F_freq].

    Level 1 (group weights):
        lambda_t = sigmoid(group_logit),  lambda_f = 1 - lambda_t
    Level 2 (within-group normalized feature weights):
        p_t = Softmax(alpha_t),           p_f = Softmax(alpha_f)
    Distance:
        d_L(i, j) = lambda_t * sum_k p_{t,k} (F_{t,i,k} - F_{t,j,k})^2
                  + lambda_f * sum_k p_{f,k} (F_{f,i,k} - F_{f,j,k})^2

    Initialized to zero logits so epoch 0 is identically equal to Concat-Euclidean.
    """

    def __init__(self, d_time: int, d_freq: int):
        super().__init__()
        self.d_time = int(d_time)
        self.d_freq = int(d_freq)
        self.group_logit = nn.Parameter(torch.zeros(1))
        self.alpha_t = nn.Parameter(torch.zeros(self.d_time))
        self.alpha_f = nn.Parameter(torch.zeros(self.d_freq))

    def get_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lambda_t = torch.sigmoid(self.group_logit).squeeze(0)
        lambda_f = 1.0 - lambda_t
        p_t = F.softmax(self.alpha_t, dim=0)
        p_f = F.softmax(self.alpha_f, dim=0)
        return lambda_t, lambda_f, p_t, p_f

    def regularization_loss(self, group_reg_weight: float = 0.1) -> torch.Tensor:
        """KL divergence from uniform distribution to prevent weight collapse."""
        lambda_t, lambda_f, p_t, p_f = self.get_weights()
        eps = 1e-12
        kl_t = torch.sum(p_t * (torch.log(p_t + eps) + np.log(self.d_time)))
        kl_f = torch.sum(p_f * (torch.log(p_f + eps) + np.log(self.d_freq)))
        kl_g = (
            lambda_t * (torch.log(lambda_t + eps) + np.log(2.0))
            + lambda_f * (torch.log(lambda_f + eps) + np.log(2.0))
        )
        return kl_t + kl_f + float(group_reg_weight) * kl_g

    @torch.no_grad()
    def pairwise_distances_no_grad(
        self,
        q_time: torch.Tensor,
        q_freq: torch.Tensor,
        r_time: torch.Tensor,
        r_freq: torch.Tensor,
    ) -> torch.Tensor:
        """Fast pairwise distance matrix (N_q, N_r) for epoch-level KNN retrieval."""
        lambda_t, lambda_f, p_t, p_f = self.get_weights()

        qt_sq = (q_time ** 2) @ p_t
        rt_sq = (r_time ** 2) @ p_t
        d_time = torch.clamp(qt_sq[:, None] + rt_sq[None, :] - 2.0 * (q_time * p_t) @ r_time.T, min=0.0)

        qf_sq = (q_freq ** 2) @ p_f
        rf_sq = (r_freq ** 2) @ p_f
        d_freq = torch.clamp(qf_sq[:, None] + rf_sq[None, :] - 2.0 * (q_freq * p_f) @ r_freq.T, min=0.0)

        return lambda_t * d_time + lambda_f * d_freq

    def knn_distances(
        self,
        q_time: torch.Tensor,
        q_freq: torch.Tensor,
        r_time: torch.Tensor,
        r_freq: torch.Tensor,
        knn_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Exact differentiable distances (B, K) on selected top-K neighbors."""
        lambda_t, lambda_f, p_t, p_f = self.get_weights()

        diff_t = q_time[:, None, :] - r_time[knn_idx]  # (B, K, d_time)
        diff_f = q_freq[:, None, :] - r_freq[knn_idx]  # (B, K, d_freq)

        d_time = torch.sum((diff_t ** 2) * p_t[None, None, :], dim=-1)
        d_freq = torch.sum((diff_f ** 2) * p_f[None, None, :], dim=-1)
        return lambda_t * d_time + lambda_f * d_freq

    def export_numpy_params(self) -> Dict[str, Any]:
        with torch.no_grad():
            lambda_t, lambda_f, p_t, p_f = self.get_weights()
            return {
                "lambda_t": float(lambda_t.cpu().item()),
                "lambda_f": float(lambda_f.cpu().item()),
                "p_t": p_t.cpu().numpy().astype(np.float64),
                "p_f": p_f.cpu().numpy().astype(np.float64),
            }


def differentiable_energy_score(
    neighbor_futures: torch.Tensor,
    weights: torch.Tensor,
    target_futures: torch.Tensor,
) -> torch.Tensor:
    """Differentiable Energy Score per query.

    Args:
        neighbor_futures: (B, K, HD)
        weights: (B, K)
        target_futures: (B, HD)
    """
    # Term 1: sum_j a_ij ||Y_j - Y_i||_2 (add tiny eps inside norm for smooth zero gradient if identical)
    diff_t = neighbor_futures - target_futures[:, None, :]
    dist_t = torch.sqrt(torch.sum(diff_t ** 2, dim=-1) + 1e-12)
    term1 = torch.sum(weights * dist_t, dim=-1)

    # Term 2: 0.5 * sum_{j,k} a_ij a_ik ||Y_j - Y_k||_2
    diff_p = neighbor_futures[:, :, None, :] - neighbor_futures[:, None, :, :]
    dist_p = torch.sqrt(torch.sum(diff_p ** 2, dim=-1) + 1e-12)
    # Zero diagonal explicitly so sqrt(eps) does not add bias
    k = neighbor_futures.shape[1]
    eye_mask = 1.0 - torch.eye(k, device=neighbor_futures.device, dtype=neighbor_futures.dtype)
    dist_p = dist_p * eye_mask[None, :, :]
    term2 = 0.5 * torch.einsum("bi,bj,bij->b", weights, weights, dist_p)

    return term1 - term2


@dataclass
class MetricTrainingResult:
    """Output of Future-score Learned Metric optimization."""

    best_params: Dict[str, Any]
    best_epoch: int
    best_val_es: float
    history: List[Dict[str, float]]
    device_used: str


def resolve_torch_device(preferred_device: str) -> torch.device:
    """Resolve requested device with safe fallback to CPU if CUDA is unavailable."""
    if preferred_device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(preferred_device)
    return torch.device("cpu")


def train_future_score_metric(
    ref_bundle: FeatureBundle,
    ref_futures: np.ndarray,
    train_bundle: FeatureBundle,
    train_futures: np.ndarray,
    val_bundle: FeatureBundle,
    val_futures: np.ndarray,
    k: int,
    train_cfg: Dict[str, Any],
    seed: int,
    preferred_device: str = "cuda:0",
    ref_episode_ids: List[str] | None = None,
    train_episode_ids: List[str] | None = None,
    val_episode_ids: List[str] | None = None,
) -> MetricTrainingResult:
    """Train TwoLevelDiagonalMetric using Energy Score on Metric Train and early stop on Validation.

    Strict anti-leakage guarantees:
        - Reference, Metric Train, and Validation episode IDs are verified disjoint.
        - Test data is never passed to or seen by this function.
        - KNN indices are recomputed every epoch (non-differentiable top-K selection),
          while distances and softmax weights inside top-K remain fully differentiable.
    """
    assert_disjoint_episode_ids(train_episode_ids, ref_episode_ids)
    assert_disjoint_episode_ids(val_episode_ids, ref_episode_ids)
    assert_disjoint_episode_ids(train_episode_ids, val_episode_ids)

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np_rng = np.random.default_rng(int(seed) + 777)

    device = resolve_torch_device(preferred_device)

    d_time = ref_bundle.time_features.shape[1]
    d_freq = ref_bundle.freq_features.shape[1]
    model = TwoLevelDiagonalMetric(d_time=d_time, d_freq=d_freq).to(device)

    r_time = torch.tensor(ref_bundle.time_features, dtype=torch.float32, device=device)
    r_freq = torch.tensor(ref_bundle.freq_features, dtype=torch.float32, device=device)
    r_fut = torch.tensor(ref_futures.reshape(ref_futures.shape[0], -1), dtype=torch.float32, device=device)

    tr_time = torch.tensor(train_bundle.time_features, dtype=torch.float32, device=device)
    tr_freq = torch.tensor(train_bundle.freq_features, dtype=torch.float32, device=device)
    tr_fut = torch.tensor(train_futures.reshape(train_futures.shape[0], -1), dtype=torch.float32, device=device)

    va_time = torch.tensor(val_bundle.time_features, dtype=torch.float32, device=device)
    va_freq = torch.tensor(val_bundle.freq_features, dtype=torch.float32, device=device)
    va_fut = torch.tensor(val_futures.reshape(val_futures.shape[0], -1), dtype=torch.float32, device=device)

    epochs = int(train_cfg.get("epochs", 150))
    batch_size = int(train_cfg.get("batch_size", 64))
    lr = float(train_cfg.get("lr", 0.05))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    reg_lambda = float(train_cfg.get("reg_lambda", 0.015))
    group_reg_weight = float(train_cfg.get("group_reg_weight", 0.10))
    tau = float(train_cfg.get("train_tau", 0.6))
    patience = int(train_cfg.get("early_stopping_patience", 25))
    min_delta = float(train_cfg.get("min_delta", 1e-5))
    grad_clip = float(train_cfg.get("grad_clip_norm", 5.0))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    @torch.no_grad()
    def evaluate_validation() -> Tuple[float, float]:
        val_dists = model.pairwise_distances_no_grad(va_time, va_freq, r_time, r_freq)
        val_knn_dists, val_knn_idx = torch.topk(val_dists, k=k, dim=1, largest=False, sorted=True)
        val_weights = F.softmax(-val_knn_dists / tau, dim=1)
        val_es = differentiable_energy_score(r_fut[val_knn_idx], val_weights, va_fut)
        val_neff = 1.0 / torch.clamp(torch.sum(val_weights ** 2, dim=1), min=1e-12)
        return float(val_es.mean().item()), float(val_neff.mean().item())

    # Evaluate epoch 0 (identical to Concat-Euclidean initialization)
    best_val_es, init_val_neff = evaluate_validation()
    best_epoch = 0
    best_params = model.export_numpy_params()
    no_improve = 0

    history: List[Dict[str, float]] = [
        {
            "epoch": 0,
            "train_loss": float("nan"),
            "train_es": float("nan"),
            "reg_loss": 0.0,
            "val_es": best_val_es,
            "lambda_t": best_params["lambda_t"],
            "lambda_f": best_params["lambda_f"],
            "train_neff": float("nan"),
            "val_neff": init_val_neff,
        }
    ]

    n_train = tr_time.shape[0]
    for epoch in range(1, epochs + 1):
        # Recompute full distance matrix and KNN indices at the start of every epoch
        with torch.no_grad():
            full_dists = model.pairwise_distances_no_grad(tr_time, tr_freq, r_time, r_freq)
            _, epoch_knn_idx = torch.topk(full_dists, k=k, dim=1, largest=False, sorted=True)

        perm = np_rng.permutation(n_train)
        epoch_losses = []
        epoch_es_list = []
        epoch_reg_list = []
        epoch_neff_list = []

        for start in range(0, n_train, batch_size):
            b_idx = torch.tensor(perm[start : start + batch_size], dtype=torch.long, device=device)
            b_knn = epoch_knn_idx[b_idx]  # detached top-K indices

            optimizer.zero_grad()
            d_knn = model.knn_distances(tr_time[b_idx], tr_freq[b_idx], r_time, r_freq, b_knn)
            a_w = F.softmax(-d_knn / tau, dim=1)
            es_batch = differentiable_energy_score(r_fut[b_knn], a_w, tr_fut[b_idx]).mean()
            reg = model.regularization_loss(group_reg_weight=group_reg_weight)
            loss = es_batch + reg_lambda * reg
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            with torch.no_grad():
                neff_b = 1.0 / torch.clamp(torch.sum(a_w ** 2, dim=1), min=1e-12)
                epoch_losses.append(float(loss.item()))
                epoch_es_list.append(float(es_batch.item()))
                epoch_reg_list.append(float(reg.item()))
                epoch_neff_list.append(float(neff_b.mean().item()))

        val_es, val_neff = evaluate_validation()
        cur_params = model.export_numpy_params()
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(epoch_losses)),
                "train_es": float(np.mean(epoch_es_list)),
                "reg_loss": float(np.mean(epoch_reg_list)),
                "val_es": val_es,
                "lambda_t": cur_params["lambda_t"],
                "lambda_f": cur_params["lambda_f"],
                "train_neff": float(np.mean(epoch_neff_list)),
                "val_neff": val_neff,
            }
        )

        if val_es < best_val_es - min_delta:
            best_val_es = val_es
            best_epoch = epoch
            best_params = cur_params
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    return MetricTrainingResult(
        best_params=best_params,
        best_epoch=best_epoch,
        best_val_es=best_val_es,
        history=history,
        device_used=str(device),
    )
