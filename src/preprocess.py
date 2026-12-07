"""Dataset auditing and shared image preprocessing utilities.

Run ``python -m src.preprocess`` from the project root to audit the local
HAM10000 files and write a manifest without changing the source dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_METADATA_PATH = DEFAULT_DATASET_DIR / "HAM10000_metadata"
DEFAULT_IMAGE_DIRS = (
    DEFAULT_DATASET_DIR / "HAM10000_images_part_1",
    DEFAULT_DATASET_DIR / "HAM10000_images_part_2",
)
CLASS_NAMES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_metadata(metadata_path: str | Path = DEFAULT_METADATA_PATH) -> pd.DataFrame:
    """Read comma- or tab-separated HAM10000 metadata, including extensionless files."""
    path = Path(metadata_path)
    if not path.is_file():
        raise FileNotFoundError(f"HAM10000 metadata file was not found: {path}")

    # pandas' delimiter sniffer handles the dataset's CSV and TSV variants.
    try:
        frame = pd.read_csv(path, sep=None, engine="python")
    except (UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not parse metadata file {path}: {error}") from error

    required = {"image_id", "dx", "lesion_id"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Metadata is missing required columns: {', '.join(sorted(missing_columns))}"
        )
    if frame["image_id"].isna().any() or frame["dx"].isna().any():
        raise ValueError("Metadata contains empty image_id or dx values.")

    frame = frame.copy()
    frame["image_id"] = frame["image_id"].astype(str).str.strip()
    frame["dx"] = frame["dx"].astype(str).str.strip().str.lower()
    frame["lesion_id"] = frame["lesion_id"].astype(str).str.strip()
    unknown_classes = sorted(set(frame["dx"]) - set(CLASS_NAMES))
    if unknown_classes:
        raise ValueError(f"Unexpected HAM10000 categories: {', '.join(unknown_classes)}")
    if frame["image_id"].duplicated().any():
        duplicates = frame.loc[frame["image_id"].duplicated(), "image_id"].head(5)
        raise ValueError(f"Duplicate image IDs in metadata: {', '.join(duplicates)}")
    return frame


def audit_dataset(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    metadata_path: str | Path | None = None,
    image_dirs: tuple[str | Path, ...] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Match every metadata row to local images and return a complete audit report.

    Missing-image rows are reported in the audit and omitted from the returned
    trainable manifest. The original metadata and images are never modified.
    """
    root = Path(dataset_dir)
    metadata = Path(metadata_path) if metadata_path is not None else root / "HAM10000_metadata"
    folders = tuple(Path(folder) for folder in image_dirs) if image_dirs else (
        root / "HAM10000_images_part_1",
        root / "HAM10000_images_part_2",
    )
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(f"Dataset image folder was not found: {folder}")

    frame = load_metadata(metadata)
    image_by_id: dict[str, Path] = {}
    for folder in folders:
        for path in folder.glob("*.jpg"):
            if path.stem in image_by_id:
                raise ValueError(f"Duplicate image file found for ID {path.stem}.")
            image_by_id[path.stem] = path.resolve()

    frame["image_path"] = frame["image_id"].map(image_by_id)
    missing_rows = frame["image_path"].isna()
    available = frame.loc[~missing_rows].copy()
    available["label"] = available["dx"].map(CLASS_TO_IDX).astype(int)
    available["image_path"] = available["image_path"].map(str)

    missing_frame = frame.loc[missing_rows]
    report: dict[str, object] = {
        "metadata_path": str(metadata.resolve()),
        "image_directories": [str(folder.resolve()) for folder in folders],
        "metadata_rows": int(len(frame)),
        "jpg_files": int(len(image_by_id)),
        "matched_rows": int(len(available)),
        "missing_image_rows": int(missing_rows.sum()),
        "missing_image_ids": missing_frame["image_id"].tolist(),
        "metadata_class_counts": {
            name: int(count)
            for name, count in frame["dx"].value_counts().reindex(CLASS_NAMES, fill_value=0).items()
        },
        "matched_class_counts": {
            name: int(count)
            for name, count in available["dx"].value_counts().reindex(CLASS_NAMES, fill_value=0).items()
        },
    }
    return available.reset_index(drop=True), report


def save_dataset_audit(
    manifest: pd.DataFrame,
    report: dict[str, object],
    output_dir: str | Path = PROJECT_ROOT / "outputs",
) -> tuple[Path, Path]:
    """Write the matched-image manifest and audit report outside the source dataset."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "dataset_manifest.csv"
    report_path = destination / "dataset_audit.json"
    manifest.to_csv(manifest_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return manifest_path, report_path


def make_image_transform(image_size: int = IMAGE_SIZE, training: bool = False) -> transforms.Compose:
    """Build the shared ResNet preprocessing; augment only training examples."""
    operations: list[transforms.Transform] = [transforms.Resize((image_size, image_size))]
    if training:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(degrees=20),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(operations)


def load_rgb_image(source: str | Path | BinaryIO | Image.Image) -> Image.Image:
    """Safely open an image source and return an independent RGB Pillow image."""
    try:
        if isinstance(source, Image.Image):
            source.load()
            return source.convert("RGB")
        with Image.open(source) as image:
            image.load()
            return image.convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError) as error:
        raise ValueError("The uploaded file is not a valid, readable image.") from error


def main() -> None:
    """Audit the local dataset and explain every unavailable metadata record."""
    manifest, report = audit_dataset()
    manifest_path, report_path = save_dataset_audit(manifest, report)
    print(f"Metadata rows: {report['metadata_rows']}")
    print(f"JPG files: {report['jpg_files']}")
    print(f"Matched images used: {report['matched_rows']}")
    print(f"Missing image records excluded: {report['missing_image_rows']}")
    print("Matched images per class:")
    for name, count in report["matched_class_counts"].items():
        print(f"  {name}: {count}")
    print(f"Manifest saved to: {manifest_path}")
    print(f"Full missing-ID audit saved to: {report_path}")


if __name__ == "__main__":
    main()