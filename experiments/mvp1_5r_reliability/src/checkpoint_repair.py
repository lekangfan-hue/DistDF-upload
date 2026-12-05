"""Task 1: Checkpoint Repair Trainer for DCLF-MVP-1.5R (Section 3).

Fixes the MVP-1.5 trainer initialization bug where `best_val_loss = float('inf')` allowed
Epoch 1 to overwrite initial model weights even when `val_loss > init_val_loss`.

STRICT RULES:
  - Copies MVP-1.5 training logic without modifying `experiments/mvp1_5_single_trajectory/src/trainer.py`.
  - Initializes `best_val_loss = init_val_loss`, `best_epoch = 0`, `best_state = deepcopy(init_state)`,
    `checkpoint_source = 'initial'`.
  - Updates best checkpoint ONLY when `math.isfinite(val_loss) and val_loss < best_val_loss - 1e-7`.
  - Clearly distinguishes `training_outcome` in {'improved', 'no_improvement', 'numerical_failure'}.
  - ZERO Oracle information, ZERO latent states, ZERO Test data enter this module.
"""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from experiments.mvp1_5_single_trajectory.src.data import TrainingDataView
from experiments.mvp1_5_single_trajectory.src.metric_model import create_mvp1_5_metric_net
from experiments.mvp1_5_single_trajectory.src.score_losses import (
    build_single_traj_score_tensors,
    energy_score_loss_batch,
    fit_train_score_baseline_scales,
    normalize_distances_and_softmax_weights,
    variogram_score_loss_batch,
)
from experiments.mvp1_5_single_trajectory.src.trainer import METHOD_TRAINING_SPECS


@dataclass
class RepairedTrainResult:
    """Repaired checkpoint result with both initial and best weights, full history, and explicit outcome."""

    method: str
    alpha: float
    include_cross_var: bool
    init_state_dict: Dict[str, torch.Tensor]
    state_dict: Dict[str, torch.Tensor]
    num_parameters: int
    init_val_loss: float
    best_val_loss: float
    best_epoch: int
    checkpoint_source: str         # "initial" | "trained_epoch"
    training_outcome: str          # "improved" | "no_improvement" | "numerical_failure"
    s_es: float
    s_vs: float
    elapsed_sec: float
    numerical_failure: bool
    failure_reasons: List[str]
    init_diagnostics: Dict[str, float]
    final_diagnostics: Dict[str, float]
    history: List[Dict[str, float]]


def _seed_everything(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _pairwise_sq_dist_torch(zq: torch.Tensor, zr: torch.Tensor) -> torch.Tensor:
    zq64 = zq.to(torch.float64)
    zr64 = zr.to(torch.float64)
    qn = torch.sum(zq64 * zq64, dim=1, keepdim=True)
    rn = torch.sum(zr64 * zr64, dim=1, keepdim=True).T
    return torch.clamp(qn + rn - 2.0 * (zq64 @ zr64.T), min=0.0)


def train_single_trajectory_metric_repaired(
    method_name: str,
    train_view: TrainingDataView,
    mvp1_5_cfg: Dict[str, Any],
    seed: int,
    device: torch.device,
    improvement_eps: float = 1.0e-7,
    epochs_override: Optional[int] = None,
    patience_override: Optional[int] = None,
    fixed_train_scales: Optional[Dict[str, float]] = None,
) -> RepairedTrainResult:
    """Train UnifiedMetricNet with fixed initial-checkpoint baseline preservation (Section 3.1)."""
    if method_name not in METHOD_TRAINING_SPECS:
        raise ValueError(f"Unknown trainable method: {method_name}")
    spec = METHOD_TRAINING_SPECS[method_name]
    alpha = float(spec["alpha"])
    include_cross = bool(spec["include_cross_var"])

    _seed_everything(seed)
    t0 = time.perf_counter()

    sc_cfg = mvp1_5_cfg["scoring"]
    m_cfg = mvp1_5_cfg["model"]
    tr_cfg = mvp1_5_cfg["training"]

    eps = float(sc_cfg.get("eps", 1.0e-8))
    train_tau = float(m_cfg.get("train_tau", 0.2))
    dist_eps = float(m_cfg.get("dist_norm_eps", 1.0e-8))
    epochs = int(epochs_override if epochs_override is not None else tr_cfg["epochs"])
    patience = int(patience_override if patience_override is not None else tr_cfg["patience"])
    batch_size = int(tr_cfg["batch_size"])
    lr = float(tr_cfg["learning_rate"])
    wd = float(tr_cfg["weight_decay"])
    grad_clip = float(tr_cfg["grad_clip_norm"])

    tr_tensors = build_single_traj_score_tensors(
        query_futures=train_view.Y_train,
        ref_futures=train_view.Y_train_ref,
        H=train_view.H,
        C_Y=train_view.C_Y,
        temporal_lags=sc_cfg["temporal_lags"],
        normalize_per_lag=bool(sc_cfg.get("normalize_per_lag", True)),
        include_cross_variable=include_cross,
        cross_variable_weight=float(sc_cfg.get("cross_variable_aux_weight", 0.25)),
        vs_p=float(sc_cfg.get("vs_p", 1.0)),
        es_beta=float(sc_cfg.get("es_beta", 1.0)),
        device=device,
    )
    va_tensors = build_single_traj_score_tensors(
        query_futures=train_view.Y_val,
        ref_futures=train_view.Y_val_ref,
        H=train_view.H,
        C_Y=train_view.C_Y,
        temporal_lags=sc_cfg["temporal_lags"],
        normalize_per_lag=bool(sc_cfg.get("normalize_per_lag", True)),
        include_cross_variable=include_cross,
        cross_variable_weight=float(sc_cfg.get("cross_variable_aux_weight", 0.25)),
        vs_p=float(sc_cfg.get("vs_p", 1.0)),
        es_beta=float(sc_cfg.get("es_beta", 1.0)),
        device=device,
    )

    if fixed_train_scales is not None and not include_cross:
        s_es = float(fixed_train_scales["s_es"])
        s_vs = float(fixed_train_scales["s_vs"])
    else:
        scales = fit_train_score_baseline_scales(tr_tensors, eps=eps)
        s_es = float(scales["s_es"])
        s_vs = float(scales["s_vs"])

    # Exact same model creation & RNG seed as MVP-1.5
    model = create_mvp1_5_metric_net(m_cfg, input_dim=int(train_view.X_train.shape[1])).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    x_tr_q = torch.as_tensor(train_view.X_train, dtype=torch.float32, device=device)
    x_tr_r = torch.as_tensor(train_view.X_train_ref, dtype=torch.float32, device=device)
    x_va_q = torch.as_tensor(train_view.X_val, dtype=torch.float32, device=device)
    x_va_r = torch.as_tensor(train_view.X_val_ref, dtype=torch.float32, device=device)

    n_tr_q = int(x_tr_q.shape[0])
    n_tr_r = int(x_tr_r.shape[0])
    n_va_r = int(x_va_r.shape[0])
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed) + 15901)

    def _eval_val() -> Dict[str, float]:
        model.eval()
        with torch.no_grad():
            zq = model.projected_embedding(x_va_q)
            zr = model.projected_embedding(x_va_r)
            d_sq = _pairwise_sq_dist_torch(zq, zr)
            w, neff = normalize_distances_and_softmax_weights(d_sq, tau=train_tau, eps=dist_eps)
            l_es = energy_score_loss_batch(w, va_tensors.d_qr, va_tensors.d_rr)
            l_vs = variogram_score_loss_batch(w, va_tensors.g_q, va_tensors.g_r, va_tensors.v_ab)
            l_es_n = l_es / (s_es + eps)
            l_vs_n = l_vs / (s_vs + eps)
            l_comb = alpha * l_es_n + (1.0 - alpha) * l_vs_n
            p_norm = math.sqrt(sum(float(torch.sum(p.detach().double() ** 2).item()) for p in model.parameters()))
            return {
                "val_es": float(l_es.mean().item()),
                "val_vs": float(l_vs.mean().item()),
                "val_es_norm": float(l_es_n.mean().item()),
                "val_vs_norm": float(l_vs_n.mean().item()),
                "val_loss": float(l_comb.mean().item()),
                "val_neff_mean": float(neff.mean().item()),
                "val_emb_std": float(zq.double().std().item()),
                "val_dist_std": float(d_sq.std().item()),
                "param_norm": p_norm,
            }

    # --- SECTION 3.1 FIX: Evaluate initial model FIRST and lock it as baseline ---
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_val = _eval_val()
    init_val_loss = float(init_val["val_loss"])

    nan_detected = not math.isfinite(init_val_loss)
    best_val_loss = init_val_loss
    best_epoch = 0
    best_state = copy.deepcopy(init_state)
    checkpoint_source = "initial"
    no_improve = 0

    history: List[Dict[str, float]] = [
        {
            "epoch": 0.0,
            "train_es": float("nan"),
            "train_vs": float("nan"),
            "train_loss": float("nan"),
            "train_neff_mean": float("nan"),
            "grad_norm": float("nan"),
            **init_val,
        }
    ]

    if not nan_detected:
        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_tr_q, generator=rng, device=device)
            tr_es_acc = 0.0
            tr_vs_acc = 0.0
            tr_loss_acc = 0.0
            tr_neff_acc = 0.0
            grad_norm_acc = 0.0
            n_batches = 0

            for start in range(0, n_tr_q, batch_size):
                idx = perm[start : start + batch_size]
                zq = model.projected_embedding(x_tr_q[idx])
                zr = model.projected_embedding(x_tr_r)
                d_sq = _pairwise_sq_dist_torch(zq, zr)
                w, neff = normalize_distances_and_softmax_weights(d_sq, tau=train_tau, eps=dist_eps)

                l_es = energy_score_loss_batch(w, tr_tensors.d_qr[idx], tr_tensors.d_rr)
                l_vs = variogram_score_loss_batch(w, tr_tensors.g_q[idx], tr_tensors.g_r, tr_tensors.v_ab)
                l_es_n = l_es / (s_es + eps)
                l_vs_n = l_vs / (s_vs + eps)
                loss = (alpha * l_es_n + (1.0 - alpha) * l_vs_n).mean()

                if not torch.isfinite(loss):
                    nan_detected = True
                    break

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                g_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip).item())
                if not math.isfinite(g_norm):
                    nan_detected = True
                    break
                optimizer.step()

                tr_es_acc += float(l_es.mean().item())
                tr_vs_acc += float(l_vs.mean().item())
                tr_loss_acc += float(loss.item())
                tr_neff_acc += float(neff.mean().item())
                grad_norm_acc += g_norm
                n_batches += 1

            if nan_detected or n_batches == 0:
                break

            va_m = _eval_val()
            rec = {
                "epoch": float(epoch),
                "train_es": tr_es_acc / n_batches,
                "train_vs": tr_vs_acc / n_batches,
                "train_loss": tr_loss_acc / n_batches,
                "train_neff_mean": tr_neff_acc / n_batches,
                "grad_norm": grad_norm_acc / n_batches,
                **va_m,
            }
            history.append(rec)

            v_loss = float(va_m["val_loss"])
            if not math.isfinite(v_loss):
                nan_detected = True
                break

            if v_loss < best_val_loss - float(improvement_eps):
                best_val_loss = v_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                checkpoint_source = "trained_epoch"
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    # Restore best checkpoint (guaranteed <= init_val_loss unless numerical failure)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    final_diag = _eval_val()
    final_diag["init_val_loss"] = init_val_loss
    final_diag["n_train_ref"] = float(n_tr_r)
    final_diag["n_val_ref"] = float(n_va_r)

    failure_reasons: List[str] = []
    if nan_detected or (not math.isfinite(best_val_loss)):
        failure_reasons.append("nan_or_nonfinite_loss_or_grad")
    if final_diag["val_emb_std"] < 1e-4:
        failure_reasons.append(f"embedding_collapse(std={final_diag['val_emb_std']:.2e})")
    if final_diag["val_dist_std"] < 1e-5:
        failure_reasons.append(f"constant_distance_matrix(std={final_diag['val_dist_std']:.2e})")
    if final_diag["val_neff_mean"] > 0.99 * float(n_va_r):
        failure_reasons.append(f"neff_near_ref_size({final_diag['val_neff_mean']:.1f}/{n_va_r})")

    # Section 3.1: Strictly separate numerical_failure from no_improvement!
    if nan_detected or (not math.isfinite(best_val_loss)):
        training_outcome = "numerical_failure"
    elif best_epoch == 0:
        training_outcome = "no_improvement"
    else:
        training_outcome = "improved"

    return RepairedTrainResult(
        method=method_name,
        alpha=alpha,
        include_cross_var=include_cross,
        init_state_dict=init_state,
        state_dict=best_state,
        num_parameters=n_params,
        init_val_loss=init_val_loss,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        checkpoint_source=checkpoint_source,
        training_outcome=training_outcome,
        s_es=s_es,
        s_vs=s_vs,
        elapsed_sec=time.perf_counter() - t0,
        numerical_failure=bool(nan_detected or (not math.isfinite(best_val_loss))),
        failure_reasons=failure_reasons,
        init_diagnostics=init_val,
        final_diagnostics=final_diag,
        history=history,
    )


def load_effective_checkpoint(
    scenario: str,
    seed: int,
    method: str,
    mvp1_5_out_dir: Path,
    mvp1_5r_out_dir: Path,
    use_repaired: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load repaired checkpoint if available (for the 13 affected runs), else original untouched MVP-1.5 checkpoint."""
    rep_path = mvp1_5r_out_dir / "repaired_checkpoints" / f"{scenario}_seed{seed}_{method}_repaired.pt"
    orig_path = mvp1_5_out_dir / "checkpoints" / f"{scenario}_seed{seed}_{method}.pt"

    if use_repaired and rep_path.exists():
        payload = torch.load(rep_path, map_location="cpu")
        meta = {
            "source_tag": "repaired_mvp1_5r",
            "checkpoint_path": str(rep_path),
            "checkpoint_source": payload.get("checkpoint_source", "initial"),
            "training_outcome": payload.get("training_outcome", "no_improvement"),
            "best_epoch": int(payload["best_epoch"]),
            "init_val_loss": float(payload["init_val_loss"]),
            "best_val_loss": float(payload["best_val_loss"]),
            "s_es": float(payload["s_es"]),
            "s_vs": float(payload["s_vs"]),
        }
        return payload["state_dict"], meta

    if not orig_path.exists():
        raise FileNotFoundError(f"Original MVP-1.5 checkpoint missing: {orig_path}")
    payload = torch.load(orig_path, map_location="cpu")
    ts = payload["train_summary"]
    meta = {
        "source_tag": "original_mvp1_5",
        "checkpoint_path": str(orig_path),
        "checkpoint_source": "trained_epoch",
        "training_outcome": "improved" if not ts.get("failed_flag", False) else "original_unrepaired",
        "best_epoch": int(ts["best_epoch"]),
        "init_val_loss": float(ts["diag_init_val_loss"]),
        "best_val_loss": float(ts["best_val_loss"]),
        "s_es": float(ts["s_es"]),
        "s_vs": float(ts["s_vs"]),
    }
    return payload["state_dict"], meta
