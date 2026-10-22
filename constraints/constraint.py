from abc import ABC, abstractmethod
from typing import Callable

import torch

from differentiable_logics.logic import Logic


class Constraint(ABC):
    def __init__(self, device: torch.device, eps: float):
        assert 0.0 <= eps <= 1.0, "eps should be within the range [0, 1]"
        self.device = device
        self.eps = torch.tensor(eps, device=self.device)

    @abstractmethod
    def get_constraint(
        self,
        log_probs: torch.Tensor,
        labels: list,
    ) -> Callable[[Logic], torch.Tensor]:
        """Return a function that evaluates the constraint under a given logic."""

    def compute_loss(
        self,
        log_probs: torch.Tensor,
        labels: list,
        logic: Logic,
    ) -> torch.Tensor:
        loss = self.get_constraint(log_probs, labels)(logic) / len(log_probs)
        assert not torch.isnan(loss).any()
        return loss
