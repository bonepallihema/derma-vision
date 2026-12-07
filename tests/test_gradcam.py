"""Grad-CAM mechanics tests using a deterministic toy convolution, not skin predictions."""

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.gradcam import generate_gradcam, make_gradcam_images


class TinyConvolutionalModel(nn.Module):
    """A tiny fixed-weight model used only to verify Grad-CAM gradient mechanics."""

    def __init__(self) -> None:
        super().__init__()
        self.layer4 = nn.Sequential(nn.Conv2d(3, 2, kernel_size=3, padding=1, bias=False), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.layer4[0].weight.fill_(0.1)
            self.fc.weight.copy_(torch.tensor([[1.0, 0.5], [-1.0, -0.5]]))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.layer4(image)
        return self.fc(self.pool(features).flatten(1))


def test_gradcam_creates_finite_normalized_map_and_overlay() -> None:
    model = TinyConvolutionalModel().eval()
    image = torch.zeros((1, 3, 16, 16), dtype=torch.float32)
    image[:, :, 6:10, 6:10] = 1.0
    cam = generate_gradcam(model, image, class_index=0)
    assert cam.shape == (16, 16)
    assert np.isfinite(cam).all()
    assert 0 <= float(cam.min()) <= float(cam.max()) <= 1
    heatmap, overlay = make_gradcam_images(Image.new("RGB", (32, 24), "white"), cam)
    assert heatmap.size == (32, 24)
    assert overlay.size == (32, 24)


def test_gradcam_rejects_batch_and_overlay_alpha_errors() -> None:
    model = TinyConvolutionalModel()
    with pytest.raises(ValueError, match="exactly one"):
        generate_gradcam(model, torch.zeros((2, 3, 16, 16)), class_index=0)
    with pytest.raises(ValueError, match="alpha"):
        make_gradcam_images(Image.new("RGB", (8, 8)), np.zeros((8, 8)), alpha=2)