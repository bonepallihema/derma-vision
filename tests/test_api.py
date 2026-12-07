"""Basic API health and invalid-upload tests without an HTTP client dependency."""

from io import BytesIO

import pytest
from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers

from backend.app import health, predict
from src.predict import DEFAULT_CHECKPOINT


def test_health_reports_checkpoint_state() -> None:
    response = health()
    assert response["status"] == "ok"
    assert response["model_ready"] is DEFAULT_CHECKPOINT.is_file()


def test_invalid_uploaded_image_is_rejected_without_a_model() -> None:
    upload = UploadFile(
        filename="bad.jpg",
        file=BytesIO(b"not an image"),
        headers=Headers({"content-type": "image/jpeg"}),
    )
    with pytest.raises(HTTPException) as error:
        predict(upload, include_gradcam=False)
    assert error.value.status_code == 400
    assert "valid, readable image" in error.value.detail