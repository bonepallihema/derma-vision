"""Tests for cautious, image-specific visual explanation measurements."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.explanation import analyze_visual_image, build_prediction_explanation


def make_centered_lesion_image() -> Image.Image:
    """Construct an artificial image for algorithm tests, not a medical example."""
    image = Image.new("RGB", (224, 224), color=(215, 190, 160))
    draw = ImageDraw.Draw(image)
    draw.ellipse((64, 56, 160, 168), fill=(90, 48, 32))
    draw.ellipse((83, 75, 120, 115), fill=(140, 80, 45))
    return image


def test_visual_analysis_returns_image_dependent_observations_and_cam_overlap() -> None:
    image = make_centered_lesion_image()
    heatmap = np.zeros((224, 224), dtype=np.float32)
    heatmap[70:145, 75:150] = 1.0

    analysis = analyze_visual_image(image, heatmap)

    assert analysis.segmentation_confidence in {"low", "moderate"}
    assert analysis.observations
    assert "Grad-CAM pixels" in analysis.gradcam_observation
    if analysis.segmentation_confidence == "moderate":
        assert analysis.mask is not None
        assert analysis.gradcam_overlap_percent is not None
        assert 0 <= analysis.gradcam_overlap_percent <= 100


def test_unsegmentable_image_explicitly_marks_visual_properties_unclear() -> None:
    image = Image.new("RGB", (128, 128), color=(120, 120, 120))
    analysis = analyze_visual_image(image, np.zeros((224, 224), dtype=np.float32))
    assert analysis.segmentation_confidence == "low"
    assert any("unclear" in item.lower() for item in analysis.observations)
    assert analysis.gradcam_overlap_percent is None
    assert "Overlap" in analysis.gradcam_observation or "overlap" in analysis.gradcam_observation


def test_visual_analysis_accepts_pillow_gradcam_image_from_existing_pipeline() -> None:
    image = make_centered_lesion_image()
    heatmap_image = Image.new("L", (224, 224), color=90)
    analysis = analyze_visual_image(image, heatmap_image)
    assert analysis.gradcam_observation


def test_explanation_compares_top_scores_without_claiming_causation() -> None:
    analysis = analyze_visual_image(
        make_centered_lesion_image(), np.ones((224, 224), dtype=np.float32)
    )
    result = {
        "class_name": "nv",
        "confidence": 0.72,
        "probabilities": {"nv": 0.72, "mel": 0.20, "bkl": 0.05, "bcc": 0.01},
    }
    explanation = build_prediction_explanation(result, "Melanocytic nevi", analysis)
    assert explanation["confidence"] == pytest.approx(0.72)
    assert [item["category"] for item in explanation["top_three"]] == ["nv", "mel", "bkl"]
    assert explanation["top_vs_runner_up_margin"] == pytest.approx(0.52)
    assert "cannot say which feature caused" in explanation["why_category_selected"]
    assert "not a calibrated probability" in explanation["confidence_meaning"]


def test_invalid_gradcam_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="finite two-dimensional"):
        analyze_visual_image(make_centered_lesion_image(), np.array([np.nan]))