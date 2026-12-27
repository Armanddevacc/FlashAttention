"""Intersection over union from a confusion matrix."""

import torch


class ConfusionMatrix:
    def __init__(self, num_classes: int, ignore_index: int, device):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64, device=device)

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        """prediction, target: integer maps of the same shape. Rows are the truth."""
        valid = target != self.ignore_index
        pairs = target[valid] * self.num_classes + prediction[valid]
        counts = torch.bincount(pairs, minlength=self.num_classes**2)
        self.matrix += counts.reshape(self.num_classes, self.num_classes)

    def iou(self) -> torch.Tensor:
        """Per class IoU, NaN for a class that never appears in the truth nor the prediction."""
        m = self.matrix.double()
        intersection = m.diag()
        union = m.sum(0) + m.sum(1) - intersection
        return intersection / union.where(union > 0, torch.full_like(union, float("nan")))
