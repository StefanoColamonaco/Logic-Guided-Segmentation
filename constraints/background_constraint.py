from typing import Callable

import torch

from differentiable_logics.logic import Logic
from constraints.constraint import Constraint


class BackgroundConstraint(Constraint):
    """Pixels outside every box take the background class."""

    def __init__(self, device: torch.device, eps: float):
        super().__init__(device, eps)

    def get_constraint(
        self,
        log_probs: torch.Tensor,
        labels: list,
    ) -> Callable[[Logic], torch.tensor]:
        bboxes = [instance_labels["bboxes"] for instance_labels in labels]

        background_mask = torch.ones(
            log_probs.shape[0],
            log_probs.shape[2],
            log_probs.shape[3],
            dtype=torch.bool,
            device=log_probs.device,
        )
        for i, batch_bboxes in enumerate(bboxes):
            for bbox in batch_bboxes:
                ymin, xmin, ymax, xmax = bbox["bbox"]
                background_mask[i, ymin:ymax, xmin:xmax] = 0

        background_logprobs = log_probs[:, 0, :, :][background_mask]
        return lambda logic: logic.UNIV_AGG(background_logprobs)
