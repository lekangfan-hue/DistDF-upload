"""A shared predictive validation criterion and initialization protection."""
from dataclasses import dataclass, field

import torch

from ..distribution.adaptive_fusion import fusion_loss


@dataclass
class ValidationCheckpoint:
    min_delta: float
    value: float = float("inf")
    epoch: int = -1
    state: dict = field(default_factory=dict)

    def observe(self, model, epoch: int, es, vs, scales) -> tuple[float, bool]:
        value = float(fusion_loss(es, vs, 0.5, scales).mean().item())
        if not torch.isfinite(torch.tensor(value)):
            raise FloatingPointError("Validation score is not finite")
        improved = value < self.value - self.min_delta
        if improved:
            self.value = value
            self.epoch = epoch
            self.state = {key: parameter.detach().cpu().clone() for key, parameter in model.state_dict().items()}
        return value, improved
