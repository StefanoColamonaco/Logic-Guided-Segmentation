from typing import Callable

import torch
import torch.nn.functional as F

from differentiable_logics.logic import Logic
from constraints.constraint import Constraint


class NeighbourConstraint(Constraint):
    """Every pixel shares its class with at least one 4-connected neighbour."""

    def __init__(self, device: torch.device, eps: float):
        super().__init__(device, eps)

    def get_constraint(
        self,
        log_probs: torch.Tensor,
        _labels: list,
    ) -> Callable[[Logic], torch.Tensor]:
        fill_value = -float('inf')

        def constraint_fn(logic: Logic) -> torch.Tensor:
            up = F.pad(log_probs, (0, 0, 1, 0), value=fill_value)[:, :, :-1, :]
            down = F.pad(log_probs, (0, 0, 0, 1), value=fill_value)[:, :, 1:, :]
            left = F.pad(log_probs, (1, 0, 0, 0), value=fill_value)[:, :, :, :-1]
            right = F.pad(log_probs, (0, 1, 0, 0), value=fill_value)[:, :, :, 1:]
            neighbors = torch.stack([up, down, left, right], dim=-1)
            neighbor_or = logic.EXIS_AGG(neighbors, dim=-1)
            impl = logic.IMPL(log_probs, neighbor_or)
            return logic.UNIV_AGG(impl)

        return constraint_fn
