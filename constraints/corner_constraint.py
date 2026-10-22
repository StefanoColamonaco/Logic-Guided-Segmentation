from typing import Callable

import torch

from differentiable_logics.logic import Logic
from constraints.constraint import Constraint


class CornerConstraint(Constraint):
    """Pixels inside a box but outside its inscribed ellipse do not take the box class."""

    def __init__(self, device: torch.device, eps: float):
        super().__init__(device, eps)

    def get_constraint(
        self,
        log_probs: torch.Tensor,
        labels: list,
    ) -> Callable[[Logic], torch.Tensor]:
        bboxes = [instance_labels["bboxes"] for instance_labels in labels]

        corner_constraints = []
        for batch_idx, batch_bboxes in enumerate(bboxes):
            for bbox in batch_bboxes:
                ymin, xmin, ymax, xmax = bbox["bbox"]
                tag = bbox["tag"]

                h = ymax - ymin
                w = xmax - xmin
                cy = (h - 1) / 2.0
                cx = (w - 1) / 2.0
                ry = h / 2.0
                rx = w / 2.0

                y = torch.arange(h, device=self.device).float()
                x = torch.arange(w, device=self.device).float()
                grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")

                normalized_y = (grid_y - cy) / (ry + 1e-6)
                normalized_x = (grid_x - cx) / (rx + 1e-6)
                corner_mask = normalized_y ** 2 + normalized_x ** 2 > 1.0

                if corner_mask.sum() == 0:
                    continue

                box_log_probs = log_probs[batch_idx, tag, ymin:ymax, xmin:xmax]
                corner_log_probs = box_log_probs[corner_mask]

                def constraint_fn(logic: Logic, current_log_probs=corner_log_probs):
                    return logic.UNIV_AGG(logic.NOT(current_log_probs))

                corner_constraints.append(constraint_fn)

        def agg_constraints(logic):
            constraints_values = [f(logic) for f in corner_constraints]
            if not constraints_values:
                return logic.UNIV_AGG(torch.tensor([], device=self.device))
            return logic.UNIV_AGG(torch.stack(constraints_values))

        return agg_constraints
