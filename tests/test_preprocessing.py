"""Tests for dataset auditing, image transforms, and leakage-safe splits."""

import pandas as pd
import pytest
import torch
from PIL import Image

from src.dataset import HAM10000Dataset, split_manifest
from src.preprocess import CLASS_NAMES, audit_dataset, load_rgb_image, make_image_transform


def test_local_dataset_paths_and_missing_records_are_reported() -> None:
    manifest, report = audit_dataset()
    assert report["metadata_rows"] == 10_015
    assert report["matched_rows"] == 9_811
    assert report["missing_image_rows"] == 204
    assert len(report["missing_image_ids"]) == 204
    assert len(manifest) == 9_811
    assert all(__import__("pathlib").Path(path).is_file() for path in manifest["image_path"])
    assert set(manifest["dx"]) == set(CLASS_NAMES)


def test_transform_converts_rgb_image_to_normalized_resnet_tensor() -> None:
    image = Image.new("RGB", (320, 240), color=(100, 120, 140))
    tensor = make_image_transform(image_size=224)(image)
    assert isinstance(tensor, torch.Tensor)
    assert tuple(tensor.shape) == (3, 224, 224)
    assert torch.isfinite(tensor).all()


def test_invalid_image_is_reported() -> None:
    with pytest.raises(ValueError, match="not a valid"):
        load_rgb_image(b"not an image")


def test_split_keeps_all_images_from_a_lesion_together_and_is_reproducible() -> None:
    manifest, _ = audit_dataset()
    first = split_manifest(manifest, seed=17)
    second = split_manifest(manifest, seed=17)
    for left, right in zip(first, second):
        assert left["image_id"].tolist() == right["image_id"].tolist()
    groups = [set(part["lesion_id"]) for part in first]
    assert not (groups[0] & groups[1])
    assert not (groups[0] & groups[2])
    assert not (groups[1] & groups[2])
    assert sum(map(len, first)) == len(manifest)


def test_dataset_surfaces_a_missing_image_instead_of_skipping_it() -> None:
    broken = pd.DataFrame(
        [{"image_path": "missing-image.jpg", "dx": "nv", "label": 5}]
    )
    with pytest.raises(FileNotFoundError, match="disappeared after audit"):
        HAM10000Dataset(broken)[0]