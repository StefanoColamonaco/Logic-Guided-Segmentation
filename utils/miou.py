import torch


class MIoUScore:
    """Accumulates per-class intersections and unions over a dataset; `ignore_class` pixels are excluded."""

    def __init__(self, num_classes: int, ignore_class: int = None, device: str = "cuda"):
        self.num_classes = num_classes if ignore_class is None else num_classes + 1
        self.ignore_class = ignore_class
        self.device = device
        self.intersections = torch.zeros(self.num_classes, device=self.device)
        self.unions = torch.zeros(self.num_classes, device=self.device)

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        if self.ignore_class is not None:
            preds[target == self.ignore_class] = self.num_classes - 1
            target[target == self.ignore_class] = self.num_classes - 1
        preds = torch.nn.functional.one_hot(preds, num_classes=self.num_classes).movedim(-1, 1)
        target = torch.nn.functional.one_hot(target, num_classes=self.num_classes).movedim(-1, 1)
        reduce_axis = list(range(2, preds.ndim))
        intersection = torch.sum(preds & target, dim=reduce_axis)
        target_sum = torch.sum(target, dim=reduce_axis)
        pred_sum = torch.sum(preds, dim=reduce_axis)
        union = target_sum + pred_sum - intersection
        self.intersections += intersection[0]
        self.unions += union[0]

    def compute(self):
        ious = self.intersections / self.unions
        ious = ious[:-1] if self.ignore_class is not None else ious
        miou = ious.nanmean()
        return miou, ious

    def reset(self):
        self.intersections.zero_()
        self.unions.zero_()
