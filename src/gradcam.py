"""Grad-CAM heatmaps for explaining ResNet50 image predictions."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torch import nn

from src.preprocess import load_rgb_image


def generate_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    class_index: int,
    target_layer: nn.Module | None = None,
) -> np.ndarray:
    """Return a normalized $0..1$ Grad-CAM map for one image and one class.

    For ResNet50 the default target is the final convolutional block
    ``layer4[-1]``. The map is an approximate visualization of influential
    regions, not evidence that a condition is present.
    """
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
        raise ValueError("Grad-CAM expects exactly one preprocessed image with shape [1, C, H, W].")
    if target_layer is None:
        layer4 = getattr(model, "layer4", None)
        if layer4 is None or len(layer4) == 0:
            raise ValueError("The model has no ResNet50 layer4; supply a convolutional target_layer.")
        target_layer = layer4[-1]

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def capture_activation(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        activations.append(output)
        output.register_hook(gradients.append)

    handle = target_layer.register_forward_hook(capture_activation)
    model.zero_grad(set_to_none=True)
    try:
        # Do not use inference_mode/no_grad: Grad-CAM needs gradients for the class score.
        logits = model(image_tensor)
        if logits.ndim != 2 or not 0 <= class_index < logits.shape[1]:
            raise ValueError("Requested Grad-CAM class index is outside the model output range.")
        logits[0, class_index].backward()
        if not activations or not gradients:
            raise RuntimeError("The selected target layer did not provide activations and gradients.")

        activation = activations[0].detach()
        gradient = gradients[0].detach()
        channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (channel_weights * activation).sum(dim=1, keepdim=True).relu()
        cam = functional.interpolate(
            cam,
            size=image_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        minimum = cam.min()
        maximum = cam.max()
        if float((maximum - minimum).item()) <= 1e-12:
            return np.zeros(tuple(cam.shape), dtype=np.float32)
        cam = (cam - minimum) / (maximum - minimum)
        return cam.cpu().numpy().astype(np.float32)
    finally:
        handle.remove()


def make_gradcam_images(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.40,
) -> tuple[Image.Image, Image.Image]:
    """Resize/colorize a normalized heatmap and blend it over the RGB original."""
    if not 0 <= alpha <= 1:
        raise ValueError("Overlay alpha must be between 0 and 1.")
    if heatmap.ndim != 2 or not np.isfinite(heatmap).all():
        raise ValueError("Heatmap must be a finite two-dimensional array.")
    normalized = np.clip(heatmap, 0.0, 1.0)
    heatmap_gray = Image.fromarray(np.uint8(normalized * 255), mode="L")
    heatmap_gray = heatmap_gray.resize(original_image.size, Image.Resampling.BILINEAR)

    # Matplotlib provides the color lookup table, avoiding an OpenCV dependency.
    from matplotlib import colormaps

    colors = colormaps["jet"](np.asarray(heatmap_gray, dtype=np.float32) / 255.0)[..., :3]
    colored = Image.fromarray(np.uint8(colors * 255), mode="RGB")
    original = load_rgb_image(original_image)
    overlay = Image.blend(original, colored, alpha=alpha)
    return colored, overlay


def explain_image(
    model: nn.Module,
    image_tensor: torch.Tensor,
    original_image: Image.Image,
    class_index: int,
    target_layer: nn.Module | None = None,
    alpha: float = 0.40,
) -> tuple[Image.Image, Image.Image]:
    """Convenience function to produce both a heatmap and its overlay."""
    parameter = next(model.parameters(), None)
    if parameter is not None:
        image_tensor = image_tensor.to(parameter.device)
    model.eval()
    heatmap = generate_gradcam(model, image_tensor, class_index, target_layer)
    return make_gradcam_images(original_image, heatmap, alpha)