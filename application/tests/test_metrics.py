import math

import torch

from application.metrics import ConfusionMatrix


def test_iou_per_class_with_ignored_pixels_and_an_absent_class():
    confusion = ConfusionMatrix(num_classes=3, ignore_index=255, device="cpu")
    target = torch.tensor([[0, 0, 1, 1, 255]])
    prediction = torch.tensor([[0, 1, 1, 1, 2]])
    confusion.update(prediction, target)
    iou = confusion.iou()
    assert iou[0].item() == 0.5  # 1 right out of 2 true and 1 predicted: 1 / (2 + 1 - 1)
    assert math.isclose(iou[1].item(), 2 / 3)
    assert math.isnan(iou[2].item())  # class 2 is predicted once, on a pixel the truth ignores: nothing to count
