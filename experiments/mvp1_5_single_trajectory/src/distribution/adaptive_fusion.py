"""Bounded historical score weights and normalized fusion."""
import torch


def bounded_weights(logits: torch.Tensor, minimum: float) -> torch.Tensor:
    if not 0 <= minimum < 0.5:
        raise ValueError("The ES weight floor must be in [0, 0.5)")
    return minimum + (1 - 2 * minimum) * torch.sigmoid(logits)


def fusion_loss(es, vs, mixing, scales):
    return mixing * (es / scales[0]) + (1.0 - mixing) * (vs / scales[1])
