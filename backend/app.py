"""Optional HTTP API; Streamlit can also use the prediction module directly."""

from __future__ import annotations

import base64
from functools import lru_cache
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.gradcam import explain_image
from src.predict import DEFAULT_CHECKPOINT, ModelBundle, predict_image, prepare_image, load_model_bundle
from src.preprocess import load_rgb_image

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
app = FastAPI(
    title="DermaVision AI API",
    description="Educational research prototype; not a medical diagnostic service.",
    version="1.0.0",
)


class PredictionResponse(BaseModel):
    category: str
    confidence: float
    uncertain: bool
    confidence_note: str
    probabilities: dict[str, float]
    gradcam_overlay_png_base64: str | None = None


@lru_cache(maxsize=1)
def get_model() -> ModelBundle:
    """Load the real trained model once per API process."""
    return load_model_bundle(DEFAULT_CHECKPOINT)


@app.get("/health")
def health() -> dict[str, object]:
    """Report service health and whether a trained model checkpoint is present."""
    return {
        "status": "ok",
        "model_ready": DEFAULT_CHECKPOINT.is_file(),
        "message": "Educational prototype only; not for diagnosis.",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(file: UploadFile = File(...), include_gradcam: bool = True) -> PredictionResponse:
    """Predict an uploaded image and optionally return an overlay as base64 PNG."""
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload a supported image file.")
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image upload exceeds the 10 MB limit.")
    try:
        image = load_rgb_image(BytesIO(raw))
        bundle = get_model()
        result = predict_image(image, bundle)
        overlay_data = None
        if include_gradcam:
            original, image_tensor = prepare_image(image, bundle.image_size)
            _heatmap, overlay = explain_image(
                bundle.model, image_tensor, original, int(result["class_index"])
            )
            buffer = BytesIO()
            overlay.save(buffer, format="PNG")
            overlay_data = base64.b64encode(buffer.getvalue()).decode("ascii")
        return PredictionResponse(
            category=str(result["class_name"]),
            confidence=float(result["confidence"]),
            uncertain=bool(result["uncertain"]),
            confidence_note=str(result["confidence_note"]),
            probabilities=result["probabilities"],
            gradcam_overlay_png_base64=overlay_data,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error