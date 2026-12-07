"""Prediction tests that never invent a trained model or its output."""

from pathlib import Path

import pytest

from src.predict import DEFAULT_CHECKPOINT, load_model_bundle, predict_image
from src.preprocess import audit_dataset


def test_missing_checkpoint_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Train the model first"):
        load_model_bundle(tmp_path / "not-trained.pth")


def test_valid_image_prediction_uses_the_real_trained_checkpoint() -> None:
    if not DEFAULT_CHECKPOINT.is_file():
        pytest.skip(
            "Requires the real trained checkpoint; training is intentionally waiting for user approval."
        )
    manifest, _report = audit_dataset()
    bundle = load_model_bundle(DEFAULT_CHECKPOINT)
    result = predict_image(manifest.iloc[0]["image_path"], bundle)
    assert result["class_name"] in bundle.idx_to_class.values()
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["confidence_note"].startswith("Softmax score")
    assert set(result["probabilities"]) == set(bundle.idx_to_class.values())