from typing import Callable

import torch

from differentiable_logics.logic import Logic
from constraints.constraint import Constraint
from constraints.scribbles_constraint import ScribblesConstraint
from constraints.bboxes_constraint import BboxesConstraint
from constraints.background_constraint import BackgroundConstraint
from constraints.neighbour_constraint import NeighbourConstraint
from constraints.filling_constraint import FillingConstraint
from constraints.superpixel_border_constraint import SuperpixelBorderConstraint
from constraints.corner_constraint import CornerConstraint


AVAILABLE_CONSTRAINTS = {
    "scribbles": ScribblesConstraint,
    "bboxes": BboxesConstraint,
    "background": BackgroundConstraint,
    "neighbours": NeighbourConstraint,
    "filling": FillingConstraint,
    "superpixel_border": SuperpixelBorderConstraint,
    "corner": CornerConstraint,
}


class AllConstraints(Constraint):
    """Conjunction of the selected constraints, each weighted equally."""

    def __init__(self, selected_constraints: list, device: torch.device, eps: float):
        super().__init__(device, eps)
        self.all_constraints = {
            name: AVAILABLE_CONSTRAINTS[name](device, eps)
            for name in selected_constraints
        }
        self.writer_dict = None

    def set_writer_dict(self, writer_dict: dict):
        self.writer_dict = writer_dict

    def __get_constraint_loss(
        self,
        constraint_name: str,
        constraint: Constraint,
        log_probs: list,
        labels: list,
        logic: Logic,
    ) -> torch.Tensor:
        total_batch_loss = 0
        for log_prob, label in zip(log_probs, labels):
            loss_value = constraint.get_constraint(log_prob, [label])(logic)
            if loss_value.isinf():
                print(f"Inf loss for constraint {constraint_name}")
            total_batch_loss += loss_value

        if torch.is_floating_point(total_batch_loss):
            total_batch_loss *= -1
            if self.writer_dict is not None:
                global_steps = self.writer_dict["train_global_steps"]
                if global_steps % 25 == 0:
                    self.writer_dict["writer"].add_scalar(
                        f"train/loss_{constraint_name}",
                        total_batch_loss / len(log_probs),
                        global_steps,
                    )

        if total_batch_loss.isnan():
            return torch.tensor(0.0, device=self.device)
        return total_batch_loss

    def get_constraint(
        self,
        log_probs: list,
        labels: list,
    ) -> Callable[[Logic], torch.Tensor]:
        return lambda logic: logic.SAT_AGG(
            [
                self.__get_constraint_loss(name, constraint, log_probs, labels, logic)
                for name, constraint in self.all_constraints.items()
            ]
        )
