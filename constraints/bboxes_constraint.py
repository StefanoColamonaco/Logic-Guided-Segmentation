from typing import Callable
from collections import defaultdict

import numpy as np
import torch

from differentiable_logics.logic import Logic
from constraints.constraint import Constraint


class BboxesConstraint(Constraint):
    """Tight-box constraint: every row and column of a box contains a pixel of its class.

    Rows and columns shared with an overlapping box may be satisfied by either class.
    """

    def __init__(self, device: torch.device, eps: float):
        super().__init__(device, eps)

    def __get_bbox_constraint(
        self,
        log_probs: torch.Tensor,
        bbox: dict,
        bboxes: list,
    ) -> Callable[[Logic], torch.tensor]:
        ymin, xmin, ymax, xmax = bbox["bbox"]
        tag = bbox["tag"]

        rows = np.arange(ymin, ymax)
        row_allowed = {r: {tag} for r in rows}
        cols = np.arange(xmin, xmax)
        column_allowed = {c: {tag} for c in cols}
        for other in bboxes:
            if np.array_equal(other["bbox"], bbox["bbox"]) and other["tag"] == tag:
                continue
            oymin, oxmin, oymax, oxmax = other["bbox"]

            row_mask = (rows >= oymin) & (rows < oymax)
            if not (xmin >= oxmax or xmax <= oxmin):
                for r in rows[row_mask]:
                    row_allowed[r].add(other["tag"])

            column_mask = (cols >= oxmin) & (cols < oxmax)
            if not (ymin >= oymax or ymax <= oymin):
                for c in cols[column_mask]:
                    column_allowed[c].add(other["tag"])

        row_groups = defaultdict(list)
        for r, allowed in row_allowed.items():
            row_groups[frozenset(allowed)].append(r)

        column_groups = defaultdict(list)
        for c, allowed in column_allowed.items():
            column_groups[frozenset(allowed)].append(c)

        def constraint_fn(logic: Logic) -> torch.Tensor:
            row_constraints = []
            for allowed_set, row_indices in row_groups.items():
                allowed_tags = list(allowed_set)
                tag_tensors = [
                    log_probs[at, row_indices, xmin:xmax]
                    for at in allowed_tags
                ]
                combined = torch.stack(tag_tensors, dim=0)
                row_or = logic.EXIS_AGG(combined, dim=0)
                row_constraint = logic.EXIS_AGG(row_or, dim=1)
                row_constraints.append(row_constraint)

            column_constraints = []
            for allowed_set, col_indices in column_groups.items():
                allowed_tags = list(allowed_set)
                tag_tensors = [
                    log_probs[at, ymin:ymax, col_indices]
                    for at in allowed_tags
                ]
                combined = torch.stack(tag_tensors, dim=0)
                column_or = logic.EXIS_AGG(combined, dim=0)
                column_constraint = logic.EXIS_AGG(column_or, dim=0)
                column_constraints.append(column_constraint)

            row_constraints = torch.cat(row_constraints)
            column_constraints = torch.cat(column_constraints)
            return logic.AND(
                logic.UNIV_AGG(row_constraints),
                logic.UNIV_AGG(column_constraints),
            )

        return constraint_fn

    def get_constraint(
        self,
        log_probs: torch.Tensor,
        labels: list,
    ) -> Callable[[Logic], torch.tensor]:
        bboxes = [instance_labels["bboxes"] for instance_labels in labels]

        bboxes_constraints = []
        for i, batch_bboxes in enumerate(bboxes):
            for bbox in batch_bboxes:
                ymin, xmin, ymax, xmax = bbox["bbox"]
                # Boxes can collapse to zero area after downscaling to the mask resolution.
                if ymin >= ymax or xmin >= xmax:
                    bboxes_constraints.append(
                        lambda logic: logic.UNIV_AGG(torch.tensor([], device=self.device))
                    )
                else:
                    bboxes_constraints.append(
                        self.__get_bbox_constraint(log_probs[i], bbox, batch_bboxes)
                    )

        def agg_constraints(logic):
            constraints_values = [f(logic) for f in bboxes_constraints]
            if not constraints_values:
                return logic.UNIV_AGG(torch.tensor([], device=self.device))
            return logic.UNIV_AGG(torch.stack(constraints_values))

        return agg_constraints
