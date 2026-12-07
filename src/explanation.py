"""Conservative, image-specific visual measurements for prediction explanations.

These measurements describe pixels and Grad-CAM locations. They do not reveal
the network's complete reasoning or establish clinical lesion morphology.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage


@dataclass
class VisualAnalysis:
    """Image-derived observations and the mask used for Grad-CAM comparison."""

    observations: list[str]
    mask: np.ndarray | None
    segmentation_confidence: str
    mask_description: str
    gradcam_observation: str
    gradcam_overlap_percent: float | None
    visible_patterns: list[str]


def _color_name(rgb: np.ndarray) -> str:
    """Map an RGB sample to a broad, non-clinical color description."""
    red, green, blue = (float(channel) / 255.0 for channel in rgb)
    maximum = max(red, green, blue)
    minimum = min(red, green, blue)
    difference = maximum - minimum
    value = maximum
    saturation = 0.0 if maximum == 0 else difference / maximum
    if value < 0.18:
        return "very dark"
    if saturation < 0.16:
        if value > 0.82:
            return "off-white"
        if value < 0.42:
            return "gray"
        return "light gray"
    hue = 0.0
    if difference:
        if maximum == red:
            hue = ((green - blue) / difference) % 6
        elif maximum == green:
            hue = (blue - red) / difference + 2
        else:
            hue = (red - green) / difference + 4
        hue *= 60
    if hue < 15 or hue >= 345:
        return "red-brown" if value < 0.62 else "red"
    if hue < 40:
        return "orange-brown"
    if hue < 65:
        return "yellow"
    if hue < 165:
        return "green"
    if hue < 200:
        return "cyan"
    if hue < 255:
        return "blue"
    if hue < 300:
        return "purple"
    return "magenta"


def _central_foreground(image: Image.Image) -> tuple[np.ndarray | None, str]:
    """Estimate a central foreground region relative to the image-edge colors.

    This simple image-processing heuristic is intentionally treated as uncertain:
    dermoscopic backgrounds, hairs, glare, and framing can all confuse it.
    """
    rgb_image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    pixels = np.asarray(rgb_image, dtype=np.float32)
    softened = np.asarray(rgb_image.filter(ImageFilter.GaussianBlur(radius=2)), dtype=np.float32)
    edge = np.concatenate(
        [softened[:12].reshape(-1, 3), softened[-12:].reshape(-1, 3),
         softened[:, :12].reshape(-1, 3), softened[:, -12:].reshape(-1, 3)],
        axis=0,
    )
    background = np.median(edge, axis=0)
    edge_distance = np.linalg.norm(edge - background, axis=1)
    threshold = max(18.0, float(np.percentile(edge_distance, 95)) + 8.0)
    distance = np.linalg.norm(softened - background, axis=2)
    candidate = distance > threshold
    candidate = ndimage.binary_closing(candidate, structure=np.ones((5, 5), dtype=bool))
    candidate = ndimage.binary_fill_holes(candidate)
    labels, component_count = ndimage.label(candidate)
    if component_count == 0:
        return None, "low"

    image_center = np.array([111.5, 111.5])
    best_mask: np.ndarray | None = None
    best_score = -1.0
    best_area_fraction = 0.0
    for component_id, component_slice in enumerate(ndimage.find_objects(labels), start=1):
        if component_slice is None:
            continue
        component = labels[component_slice] == component_id
        area = int(component.sum())
        area_fraction = area / float(224 * 224)
        if area_fraction < 0.025 or area_fraction > 0.78:
            continue
        rows, columns = np.nonzero(component)
        center = np.array(
            [rows.mean() + component_slice[0].start, columns.mean() + component_slice[1].start]
        )
        center_distance = float(np.linalg.norm(center - image_center)) / 158.0
        centeredness = max(0.0, 1.0 - center_distance)
        area_plausibility = min(1.0, area_fraction / 0.08, (0.78 - area_fraction) / 0.25)
        score = area * (0.35 + centeredness) * max(0.0, area_plausibility)
        if score > best_score:
            best_score = score
            full_mask = np.zeros((224, 224), dtype=bool)
            full_mask[component_slice] = component
            best_mask = full_mask
            best_area_fraction = area_fraction

    if best_mask is None:
        return None, "low"
    contrast = float(np.median(distance[best_mask]) - np.median(distance[~best_mask]))
    center_rows, center_columns = np.nonzero(best_mask)
    center_offset = float(
        np.linalg.norm(np.array([center_rows.mean(), center_columns.mean()]) - image_center)
    ) / 158.0
    # Confidence here is only confidence in a usable image-processing mask.
    if contrast < 10 or center_offset > 0.60 or best_area_fraction < 0.04:
        return best_mask, "low"
    if contrast > 24 and center_offset < 0.32:
        return best_mask, "moderate"
    return best_mask, "low"


def _quadrant_name(row: float, column: float) -> str:
    vertical = "upper" if row < 112 else "lower"
    horizontal = "left" if column < 112 else "right"
    return f"{vertical}-{horizontal}"


def analyze_visual_image(
    image: Image.Image,
    heatmap: np.ndarray | Image.Image,
) -> VisualAnalysis:
    """Measure coarse color/shape/texture and compare them with Grad-CAM pixels.

    If the image-derived foreground estimate is weak, morphology observations are
    explicitly marked unclear instead of being guessed.
    """
    if isinstance(heatmap, Image.Image):
        heatmap_array = np.asarray(heatmap.convert("L"), dtype=np.float32) / 255.0
    else:
        heatmap_array = np.asarray(heatmap, dtype=np.float32)
    if heatmap_array.ndim != 2 or not np.isfinite(heatmap_array).all():
        raise ValueError("Grad-CAM heatmap must be a finite two-dimensional array.")
    rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    pixels = np.asarray(rgb, dtype=np.uint8)
    if pixels.size == 0:
        raise ValueError("Cannot analyze an empty image.")

    mask, segmentation_confidence = _central_foreground(rgb)
    observations: list[str] = []
    visible_patterns: list[str] = []
    mask_description = "The approximate central region could not be separated reliably from the surrounding image."
    overlap_percent: float | None = None

    if mask is None or segmentation_confidence == "low":
        observations.extend(
            [
                "Color distribution: colors are visible in the image, but an automatic center-region estimate was not reliable enough to summarize a lesion-specific palette.",
                "Shape and border: unclear — the image-processing step could not confidently separate a lesion-shaped region from background, hairs, or lighting variation.",
                "Symmetry: unclear because a reliable region boundary was not available.",
                "Texture and internal variation: visible local contrast may come from the lesion, hairs, lighting, or image capture; it cannot be separated confidently here.",
            ]
        )
    else:
        mask_description = "A centered, contrasting region was estimated from image-edge colors; this is an image-processing approximation, not a medical segmentation."
        sampled = pixels[mask]
        color_names = np.array([_color_name(color) for color in sampled])
        names, counts = np.unique(color_names, return_counts=True)
        order = np.argsort(counts)[::-1][:3]
        color_summary = ", ".join(
            f"{names[index]} ({counts[index] / len(sampled):.0%})" for index in order
        )
        observations.append(f"Color distribution in the estimated region: {color_summary}.")
        visible_patterns.append(f"estimated colors: {color_summary}")

        rows, columns = np.nonzero(mask)
        height = int(rows.max() - rows.min() + 1)
        width = int(columns.max() - columns.min() + 1)
        aspect_ratio = max(height, width) / max(1, min(height, width))
        if aspect_ratio < 1.2:
            shape_description = "approximately round in its bounding outline"
        elif aspect_ratio < 1.65:
            shape_description = "somewhat oval or elongated in its bounding outline"
        else:
            shape_description = "elongated in its bounding outline"
        observations.append(f"Shape estimate: {shape_description} (approximate aspect ratio {aspect_ratio:.2f}).")
        visible_patterns.append(shape_description)

        mask_height, mask_width = mask.shape
        centered = mask[:, ::-1]
        horizontal_symmetry = float((mask & centered).sum() / max(1, (mask | centered).sum()))
        centered_vertical = mask[::-1, :]
        vertical_symmetry = float((mask & centered_vertical).sum() / max(1, (mask | centered_vertical).sum()))
        symmetry = (horizontal_symmetry + vertical_symmetry) / 2
        symmetry_text = "more similar across horizontal/vertical flips" if symmetry >= 0.70 else "different across horizontal/vertical flips"
        observations.append(
            f"Approximate symmetry of the estimated pixel mask: {symmetry_text} (overlap score {symmetry:.2f}); this depends on the automatic boundary estimate."
        )
        visible_patterns.append(symmetry_text)
        observations.append(
            "Border appearance: the measured outline belongs to an automatically estimated pixel region, not a verified lesion boundary; hairs, lighting, and nearby skin may affect its apparent edge."
        )

        gray = np.asarray(rgb.convert("L"), dtype=np.float32)[mask]
        luminance_spread = float(np.std(gray))
        texture_text = "lower" if luminance_spread < 25 else "moderate" if luminance_spread < 50 else "higher"
        observations.append(
            f"Within-region pixel variation: {texture_text} grayscale contrast (standard deviation {luminance_spread:.1f}/255); hairs, lighting, and compression can affect this measurement."
        )
        visible_patterns.append(f"{texture_text} grayscale contrast")
        # A non-clinical boundary proxy is included only as a raw measurement.
        boundary = mask ^ ndimage.binary_erosion(mask)
        perimeter = int(boundary.sum())
        area = int(mask.sum())
        compactness = (perimeter * perimeter) / max(4 * np.pi * area, 1)
        observations.append(
            f"Estimated outline complexity proxy: {compactness:.1f} (perimeter-squared divided by area); it is sensitive to segmentation and resolution, not a clinical border assessment."
        )

    resized_heatmap = np.asarray(
        Image.fromarray(np.uint8(np.clip(heatmap_array, 0, 1) * 255)).resize(
            (224, 224), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0
    threshold = float(np.percentile(resized_heatmap, 85))
    active = resized_heatmap >= threshold
    active_rows, active_columns = np.nonzero(active)
    if len(active_rows):
        focus_row = float(active_rows.mean())
        focus_column = float(active_columns.mean())
        quadrant = _quadrant_name(focus_row, focus_column)
    else:
        quadrant = "unclear"
    if mask is not None and segmentation_confidence != "low" and active.any():
        overlap_percent = float(mask[active].mean() * 100)
        gradcam_observation = (
            f"The strongest 15% of Grad-CAM pixels are concentrated around the {quadrant} image area. "
            f"About {overlap_percent:.0f}% of those high-activation pixels overlap the estimated central region."
        )
    else:
        gradcam_observation = (
            f"The strongest 15% of Grad-CAM pixels are concentrated around the {quadrant} image area. "
            "Overlap with a lesion region is unclear because the automatic region estimate was not reliable."
        )

    return VisualAnalysis(
        observations=observations,
        mask=mask,
        segmentation_confidence=segmentation_confidence,
        mask_description=mask_description,
        gradcam_observation=gradcam_observation,
        gradcam_overlap_percent=overlap_percent,
        visible_patterns=visible_patterns,
    )


def build_prediction_explanation(
    result: dict[str, object],
    display_name: str,
    analysis: VisualAnalysis,
) -> dict[str, object]:
    """Assemble observed measurements and score comparisons without claiming causality."""
    probabilities = result["probabilities"]
    if not isinstance(probabilities, dict) or not probabilities:
        raise ValueError("Prediction result must include per-class scores.")
    ordered = sorted(probabilities.items(), key=lambda item: float(item[1]), reverse=True)
    top_score = float(ordered[0][1])
    runner_score = float(ordered[1][1]) if len(ordered) > 1 else 0.0
    margin = max(0.0, top_score - runner_score)
    pattern_text = "; ".join(analysis.visible_patterns) if analysis.visible_patterns else "no reliable lesion-specific visual pattern summary"
    why_text = (
        f"{display_name} received the highest score ({top_score:.1%}) among the model's seven outputs. "
        f"The image-processing observations include {pattern_text}. These are image-level measurements "
        "that were available to the classifier, not verified class-specific signs. This ResNet50 does not "
        "expose a reliable rule linking a named visual feature to a category, so we cannot say which feature "
        "caused the selection or claim this is the network's exact internal reasoning."
    )
    simple_text = (
        f"The model ranked {display_name} first for this image, with a softmax score of {top_score:.1%}. "
        f"The image observations and highlighted Grad-CAM area show which pixels were measured and where "
        "the model response was strongest. They help describe the output, but do not confirm a condition."
    )
    return {
        "predicted_category": display_name,
        "confidence": top_score,
        "confidence_meaning": (
            "This is the model's relative softmax score for its top category among these seven outputs. "
            "It is not a calibrated probability of disease or medical certainty."
        ),
        "visual_observations": analysis.observations,
        "segmentation_note": analysis.mask_description,
        "segmentation_confidence": analysis.segmentation_confidence,
        "why_category_selected": why_text,
        "gradcam_explanation": (
            analysis.gradcam_observation
            + " Grad-CAM is an approximate, class-specific visualization of influential network activations; "
            "it is not proof of a diagnosis and does not identify a clinical cause."
        ),
        "gradcam_overlap_percent": analysis.gradcam_overlap_percent,
        "top_three": [
            {"category": name, "score": float(score)} for name, score in ordered[:3]
        ],
        "top_vs_runner_up_margin": margin,
        "comparison_note": (
            f"The top score is higher by {margin * 100:.1f} percentage points than the second-ranked model score. "
            "All listed values are model outputs, not medically verified disease probabilities. "
            "No clinical reason is inferred for lower-ranked categories."
        ),
        "simple_explanation": simple_text,
    }