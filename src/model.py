"""ResNet50 model construction shared by training and inference."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


def build_resnet50(num_classes: int = 7, pretrained: bool = True) -> nn.Module:
    """Build ResNet50 and replace its ImageNet head with the project classes.

    Pretrained weights are requested explicitly by default. If they cannot be
    obtained, torchvision raises an error; this function never silently falls
    back to random initialization.
    """
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model