"""Unified Oracle-supervised metric training loop (Huber-log regression + Softplus ranking).

Important methodological disclosure:
    Training uses Posterior Oracle score divergences strictly on the training split
    (Oracle-supervised metric learning simulation) to validate representational feasibility
    and score complementarity under controlled distributions. Validation split selects
    best checkpoint and alpha; Test split NEVER participates in training or selection.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from experiments.mvp1_3_structure_scoring.src.metric.metric_model import UnifiedMetricNet
from experiments.mvp1_3_structure_scoring.src.metric.pair_sampler import (
    SharedPairTripletSet,
    orient_triplets_for_target,
)
from experiments.mvp1_3_structure_scoring.src.utils.reproducibility import set_global_seed


@dataclass
class MetricTrainingResult:
    """Trained UnifiedMetricNet checkpoint, training curve, and timing metadata."""

    method_name: str
    state_dict: Dict[str, torch.Tensor]
    num_parameters: int
    best_epoch: int
    best_val_loss: float
    alpha_used: float
    n_train_pairs: int
    n_train_triplets: int
    elapsed_sec: float
    history: List[Dict[str, float]]


def train_unified_metric(
    method_name: str,
    X_train: np.ndarray,
    X_val: np.ndarray,
    D_train_norm: np.ndarray,
    D_val_norm: np.ndarray,
    train_pt: SharedPairTripletSet,
    val_pt: SharedPairTripletSet,
    metric_cfg: Dict[str, Any],
    seed: int,
    device: torch.device,
    alpha_override: Optional[float] = None,
) -> MetricTrainingResult:
    """Train UnifiedMetricNet with Huber(log(1+d), log(1+D)) + alpha * Softplus(d_pos - d_neg + m)."""
    set_global_seed(seed)
    t0 = time.perf_counter()

    arch_cfg = metric_cfg["architecture"]
    tr_cfg = metric_cfg["training"]
    alpha = float(tr_cfg["rank_loss_weight"] if alpha_override is None else alpha_override)
    margin = float(tr_cfg.get("rank_margin", 0.1))
    huber_delta = float(tr_cfg.get("huber_delta", 0.5))
    epochs = int(tr_cfg["epochs"])
    batch_size = int(tr_cfg["batch_size"])
    lr = float(tr_cfg["learning_rate"])
    wd = float(tr_cfg["weight_decay"])
    patience = int(tr_cfg.get("early_stopping_patience", 40))

    model = UnifiedMetricNet(
        input_dim=int(X_train.shape[1]),
        hidden_dim=int(arch_cfg["hidden_dim"]),
        embedding_dim=int(arch_cfg["embedding_dim"]),
        dropout=float(arch_cfg.get("dropout", 0.0)),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    # Move feature tensors and fixed pair/triplet targets to GPU once for ultra-fast training
    x_tr_t = torch.as_tensor(X_train, dtype=torch.float32, device=device)
    x_va_t = torch.as_tensor(X_val, dtype=torch.float32, device=device)

    pi_tr = torch.as_tensor(train_pt.pair_i, dtype=torch.long, device=device)
    pj_tr = torch.as_tensor(train_pt.pair_j, dtype=torch.long, device=device)
    y_tr = torch.as_tensor(D_train_norm[train_pt.pair_i, train_pt.pair_j], dtype=torch.float32, device=device)
    log_y_tr = torch.log1p(torch.clamp(y_tr, min=0.0))

    ta_np, tp_np, tn_np = orient_triplets_for_target(
        train_pt.trip_a, train_pt.trip_b, train_pt.trip_c, D_train_norm
    )
    has_triplets = len(ta_np) >= batch_size and alpha > 0.0
    if has_triplets:
        ta_tr = torch.as_tensor(ta_np, dtype=torch.long, device=device)
        tp_tr = torch.as_tensor(tp_np, dtype=torch.long, device=device)
        tn_tr = torch.as_tensor(tn_np, dtype=torch.long, device=device)
    else:
        ta_tr = tp_tr = tn_tr = None

    # Validation tensors
    pi_va = torch.as_tensor(val_pt.pair_i, dtype=torch.long, device=device)
    pj_va = torch.as_tensor(val_pt.pair_j, dtype=torch.long, device=device)
    log_y_va = torch.log1p(
        torch.clamp(
            torch.as_tensor(D_val_norm[val_pt.pair_i, val_pt.pair_j], dtype=torch.float32, device=device),
            min=0.0,
        )
    )
    va_a_np, va_p_np, va_n_np = orient_triplets_for_target(
        val_pt.trip_a, val_pt.trip_b, val_pt.trip_c, D_val_norm
    )
    has_val_triplets = len(va_a_np) > 0 and alpha > 0.0
    if has_val_triplets:
        ta_va = torch.as_tensor(va_a_np, dtype=torch.long, device=device)
        tp_va = torch.as_tensor(va_p_np, dtype=torch.long, device=device)
        tn_va = torch.as_tensor(va_n_np, dtype=torch.long, device=device)
    else:
        ta_va = tp_va = tn_va = None

    n_pairs = len(pi_tr)
    n_trips = len(ta_np)
    steps_per_epoch = max(1, n_pairs // batch_size)
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed) + 9001)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dev: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        perm_p = torch.randperm(n_pairs, generator=rng, device=device)
        if has_triplets:
            perm_t = torch.randperm(n_trips, generator=rng, device=device)
        tr_reg_acc = torch.zeros((), dtype=torch.float32, device=device)
        tr_rank_acc = torch.zeros((), dtype=torch.float32, device=device)

        for step in range(steps_per_epoch):
            s = step * batch_size
            e = min(s + batch_size, n_pairs)
            idx_p = perm_p[s:e]

            z_all = model.projected_embedding(x_tr_t)
            diff_p = z_all[pi_tr[idx_p]] - z_all[pj_tr[idx_p]]
            d_p = torch.sum(diff_p * diff_p, dim=-1)
            loss_reg = F.huber_loss(torch.log1p(d_p), log_y_tr[idx_p], delta=huber_delta)

            if has_triplets and ta_tr is not None:
                ts = (step * batch_size) % n_trips
                te = min(ts + batch_size, n_trips)
                idx_t = perm_t[ts:te]
                za = z_all[ta_tr[idx_t]]
                zp = z_all[tp_tr[idx_t]]
                zn = z_all[tn_tr[idx_t]]
                d_pos = torch.sum((za - zp) ** 2, dim=-1)
                d_neg = torch.sum((za - zn) ** 2, dim=-1)
                loss_rank = F.softplus(d_pos - d_neg + margin).mean()
                loss = loss_reg + alpha * loss_rank
                tr_rank_acc += loss_rank.detach()
            else:
                loss = loss_reg

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            tr_reg_acc += loss_reg.detach()

        # Validation evaluation (single sync per epoch)
        model.eval()
        with torch.no_grad():
            z_va = model.projected_embedding(x_va_t)
            d_va = torch.sum((z_va[pi_va] - z_va[pj_va]) ** 2, dim=-1)
            val_reg_t = F.huber_loss(torch.log1p(d_va), log_y_va, delta=huber_delta)
            if has_val_triplets and ta_va is not None:
                d_vp = torch.sum((z_va[ta_va] - z_va[tp_va]) ** 2, dim=-1)
                d_vn = torch.sum((z_va[ta_va] - z_va[tn_va]) ** 2, dim=-1)
                val_rank_t = F.softplus(d_vp - d_vn + margin).mean()
            else:
                val_rank_t = torch.zeros((), dtype=torch.float32, device=device)
            val_total = float((val_reg_t + alpha * val_rank_t).item())

        if epoch == 1 or epoch % 10 == 0 or val_total < best_val_loss:
            history.append(
                {
                    "epoch": epoch,
                    "train_reg": float(tr_reg_acc.item()) / steps_per_epoch,
                    "train_rank": float(tr_rank_acc.item()) / steps_per_epoch,
                    "val_reg": float(val_reg_t.item()),
                    "val_rank": float(val_rank_t.item()),
                    "val_total": val_total,
                }
            )

        if val_total < best_val_loss - 1e-6:
            best_val_loss = val_total
            best_epoch = epoch
            best_state_dev = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    best_state = {k: v.cpu() for k, v in best_state_dev.items()}

    return MetricTrainingResult(
        method_name=method_name,
        state_dict=best_state,
        num_parameters=n_params,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        alpha_used=alpha,
        n_train_pairs=n_pairs,
        n_train_triplets=n_trips,
        elapsed_sec=time.perf_counter() - t0,
        history=history,
    )
