"""Load a trained checkpoint and classify one dermoscopic image."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import torch
from PIL import Image
from torch import nn

from src.model import build_resnet50
from src.preprocess import (
    CLASS_NAMES,
    IMAGE_SIZE,
    PROJECT_ROOT,
    load_rgb_image,
    make_image_transform,
)

DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "skin_disease_model.pth"
DEFAULT_MAPPING = PROJECT_ROOT / "models" / "label_mapping.json"


@dataclass
class ModelBundle:
    """The trained network and the exact label/preprocessing information it needs."""

    model: nn.Module
    idx_to_class: dict[int, str]
    image_size: int
    device: torch.device


def load_model_bundle(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    mapping_path: str | Path | None = DEFAULT_MAPPING,
    device: torch.device | str | None = None,
) -> ModelBundle:
    """Load a real trained checkpoint; never substitute untrained model weights."""
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.is_file():
        raise FileNotFoundError(
            f"Trained model checkpoint is missing: {checkpoint_file}. "
            "Train the model first with `python -m src.train`."
        )
    chosen_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        checkpoint = torch.load(checkpoint_file, map_location=chosen_device, weights_only=True)
    except Exception as error:
        raise ValueError(f"Could not read the model checkpoint {checkpoint_file}: {error}") from error
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is not in the DermaVision AI format.")

    class_to_idx = checkpoint.get("class_to_idx")
    if not isinstance(class_to_idx, dict) and mapping_path is not None:
        mapping_file = Path(mapping_path)
        if not mapping_file.is_file():
            raise FileNotFoundError(f"Label mapping file is missing: {mapping_file}")
        mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        class_to_idx = {name: int(index) for index, name in mapping.items()}
    if not isinstance(class_to_idx, dict):
        raise ValueError("Checkpoint does not contain a valid class-to-index mapping.")
    class_to_idx = {str(name): int(index) for name, index in class_to_idx.items()}
    if set(class_to_idx) != set(CLASS_NAMES) or set(class_to_idx.values()) != set(range(len(CLASS_NAMES))):
        raise ValueError("Checkpoint label mapping does not match the seven expected HAM10000 classes.")

    model = build_resnet50(num_classes=len(CLASS_NAMES), pretrained=False)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (RuntimeError, TypeError) as error:
        raise ValueError(f"Checkpoint weights do not match ResNet50: {error}") from error
    model.to(chosen_device)
    model.eval()
    return ModelBundle(
        model=model,
        idx_to_class={index: name for name, index in class_to_idx.items()},
        image_size=int(checkpoint.get("image_size", IMAGE_SIZE)),
        device=chosen_device,
    )


def prepare_image(source: str | Path | BinaryIO | Image.Image, image_size: int = IMAGE_SIZE) -> tuple[Image.Image, torch.Tensor]:
    """Return the validated RGB image and the normalized single-image tensor."""
    image = load_rgb_image(source)
    tensor = make_image_transform(image_size=image_size)(image).unsqueeze(0)
    return image, tensor


def predict_image(
    source: str | Path | BinaryIO | Image.Image,
    bundle: ModelBundle,
    uncertainty_threshold: float = 0.60,
) -> dict[str, object]:
    """Return the top model category and its uncalibrated softmax score."""
    if not 0 <= uncertainty_threshold <= 1:
        raise ValueError("Uncertainty threshold must be between 0 and 1.")
    _image, tensor = prepare_image(source, image_size=bundle.image_size)
    tensor = tensor.to(bundle.device)
    try:
        with torch.inference_mode():
            logits = bundle.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0].detach().cpu()
    except (RuntimeError, ValueError) as error:
        raise RuntimeError(f"Model prediction failed: {error}") from error
    confidence, predicted_index = probabilities.max(dim=0)
    index = int(predicted_index.item())
    return {
        "class_name": bundle.idx_to_class[index],
        "class_index": index,
        "confidence": float(confidence.item()),
        "uncertain": float(confidence.item()) < uncertainty_threshold,
        "uncertainty_threshold": uncertainty_threshold,
        "probabilities": {
            bundle.idx_to_class[class_index]: float(probabilities[class_index].item())
            for class_index in range(len(probabilities))
        },
        "confidence_note": "Softmax score; it is not calibrated and is not medical certainty.",
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to one dermoscopic image")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    loaded_model = load_model_bundle(args.checkpoint)
    print(json.dumps(predict_image(args.image, loaded_model), indent=2))