from typing import Callable

import torch
import torch.nn.functional as F

from differentiable_logics.logic import Logic
from constraints.constraint import Constraint


class SuperpixelBorderConstraint(Constraint):
    """Adjacent pixels in the same superpixel take the same class."""

    def __init__(self, device: torch.device, eps: float):
        super().__init__(device, eps)

    def get_constraint(
        self,
        log_probs: torch.Tensor,
        labels: list,
    ) -> Callable[[Logic], torch.Tensor]:
        def constraint_fn(logic: Logic) -> torch.Tensor:
            constraints = []
            for i in range(log_probs.shape[0]):
                oversegmentation = labels[i]["oversegmentation"][0].to(self.device)
                log_probs_sample = log_probs[i][:, :oversegmentation.shape[0], :oversegmentation.shape[1]]

                up = F.pad(oversegmentation, (0, 0, 1, 0), value=-1)[:-1, :]
                left = F.pad(oversegmentation, (1, 0, 0, 0), value=-1)[:, :-1]

                log_probs_up = F.pad(log_probs_sample, (0, 0, 1, 0), value=float("-inf"))[:, :-1, :]
                log_probs_left = F.pad(log_probs_sample, (1, 0, 0, 0), value=float("-inf"))[:, :, :-1]

                same_class_log_prob_up = logic.EXIS_AGG(
                    logic.AND(log_probs_sample, log_probs_up),
                    dim=0
                )
                same_class_log_prob_left = logic.EXIS_AGG(
                    logic.AND(log_probs_sample, log_probs_left),
                    dim=0
                )
                different_class_up = logic.NOT(same_class_log_prob_up)
                different_class_left = logic.NOT(same_class_log_prob_left)

                implied_up = torch.zeros(oversegmentation.shape, device=self.device) + self.eps
                implied_up[oversegmentation != up] = 1 - self.eps
                implied_up = torch.log(implied_up)
                constraints.append(logic.IMPL(different_class_up, implied_up))

                implied_left = torch.zeros(oversegmentation.shape, device=self.device) + self.eps
                implied_left[oversegmentation != left] = 1 - self.eps
                implied_left = torch.log(implied_left)
                constraints.append(logic.IMPL(different_class_left, implied_left))

            return logic.UNIV_AGG(torch.cat(constraints))

        return constraint_fn
