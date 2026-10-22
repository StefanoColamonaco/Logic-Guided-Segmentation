import torch


class DiceScore:
    def __init__(self, num_classes: int, ignore_class: int = None, device: str = "cuda"):
        self.num_classes = num_classes if ignore_class is None else num_classes + 1
        self.ignore_class = ignore_class
        self.device = device
        self.intersections = torch.zeros(self.num_classes, device=self.device)
        self.cardinalities = torch.zeros(self.num_classes, device=self.device)

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        if self.ignore_class is not None:
            preds[target == self.ignore_class] = self.num_classes - 1
            target[target == self.ignore_class] = self.num_classes - 1

        preds = torch.nn.functional.one_hot(preds, num_classes=self.num_classes).movedim(-1, 1)
        target = torch.nn.functional.one_hot(target, num_classes=self.num_classes).movedim(-1, 1)

        reduce_axis = list(range(2, preds.ndim))
        intersection = torch.sum(preds & target, dim=reduce_axis)
        cardinality = torch.sum(preds + target, dim=reduce_axis)

        self.intersections += intersection[0]
        self.cardinalities += cardinality[0]

    def compute(self):
        dice_scores = (2. * self.intersections + 1e-6) / (self.cardinalities + 1e-6)

        if self.ignore_class is not None:
            dice_scores = dice_scores[:-1]

        mean_dice = dice_scores.nanmean()
        return mean_dice, dice_scores

    def reset(self):
        self.intersections.zero_()
        self.cardinalities.zero_()
