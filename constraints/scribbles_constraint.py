from typing import Callable

import torch

from differentiable_logics.logic import Logic
from constraints.constraint import Constraint


class ScribblesConstraint(Constraint):
    """Every scribbled pixel takes the class of its scribble."""

    def __init__(self, device: torch.device, eps: float):
        super().__init__(device, eps)

    def get_constraint(
        self,
        log_probs: torch.Tensor,
        labels: list,
    ) -> Callable[[Logic], torch.tensor]:
        scribbles = [instance_labels["scribbles"] for instance_labels in labels]

        batch_size, _, height, width = log_probs.shape
        scribbles_target = torch.full(
            (batch_size, height, width), -1, dtype=torch.long, device=self.device
        )

        for i, batch_scribbles in enumerate(scribbles):
            for scribble in batch_scribbles:
                scribble_coords = torch.tensor(scribble["scribble"], device=self.device)
                scribbles_target[i, scribble_coords[:, 0], scribble_coords[:, 1]] = scribble["tag"]

        valid_mask = scribbles_target >= 0
        scribbles_logprobs = log_probs.permute(0, 2, 3, 1)[valid_mask, scribbles_target[valid_mask]]
        scribbles_logprobs = scribbles_logprobs[scribbles_logprobs > float("-inf")]
        return lambda logic: logic.UNIV_AGG(scribbles_logprobs)
