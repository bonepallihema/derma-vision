"""HAM10000 manifest splitting and PyTorch dataset implementation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from src.preprocess import CLASS_TO_IDX, IMAGE_SIZE, load_rgb_image, make_image_transform


class HAM10000Dataset(Dataset):
    """Load one manifest row at a time so the image dataset stays memory-light."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        training: bool = False,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        required = {"image_path", "dx", "label"}
        if not required.issubset(manifest.columns):
            raise ValueError(f"Manifest must contain: {', '.join(sorted(required))}")
        if manifest.empty:
            raise ValueError("Cannot create a dataset from an empty manifest.")
        self.manifest = manifest.reset_index(drop=True).copy()
        self.transform = make_image_transform(image_size=image_size, training=training)

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int):
        row = self.manifest.iloc[index]
        image_path = Path(str(row["image_path"]))
        if not image_path.is_file():
            raise FileNotFoundError(f"Dataset image disappeared after audit: {image_path}")
        try:
            image = load_rgb_image(image_path)
        except ValueError as error:
            raise ValueError(f"Could not read dataset image {image_path}: {error}") from error
        return self.transform(image), int(row["label"])


def split_manifest(
    manifest: pd.DataFrame,
    seed: int = 42,
    test_fraction: float = 0.10,
    validation_fraction: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create reproducible lesion-grouped train/validation/test splits.

    StratifiedGroupKFold keeps images from the same lesion together while
    approximately preserving the seven class distributions in each split.
    """
    required = {"dx", "lesion_id", "label"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest must contain: {', '.join(sorted(required))}")
    if not 0 < test_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Validation and test fractions must be between 0 and 1.")
    if test_fraction + validation_fraction >= 1:
        raise ValueError("Train, validation, and test fractions must leave training data.")

    data = manifest.reset_index(drop=True).copy()
    if data.empty:
        raise ValueError("Cannot split an empty manifest.")
    if data["lesion_id"].isna().any() or data["lesion_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Every record needs a lesion_id for leakage-safe splitting.")
    inconsistent = data.groupby("lesion_id")["dx"].nunique()
    if (inconsistent > 1).any():
        raise ValueError("Some lesion_id values have multiple labels; resolve them before splitting.")

    # A lesion's label is shared by its image records, so row-level stratification
    # remains valid while the group constraint prevents lesion overlap.
    test_folds = max(2, round(1 / test_fraction))
    test_splitter = StratifiedGroupKFold(n_splits=test_folds, shuffle=True, random_state=seed)
    train_validation_indices, test_indices = next(
        test_splitter.split(data, data["label"], groups=data["lesion_id"])
    )
    train_validation = data.iloc[train_validation_indices].reset_index(drop=True)

    validation_share = validation_fraction / (1 - test_fraction)
    validation_folds = max(2, round(1 / validation_share))
    validation_splitter = StratifiedGroupKFold(
        n_splits=validation_folds, shuffle=True, random_state=seed + 1
    )
    train_indices, validation_indices = next(
        validation_splitter.split(
            train_validation,
            train_validation["label"],
            groups=train_validation["lesion_id"],
        )
    )
    train = train_validation.iloc[train_indices].reset_index(drop=True)
    validation = train_validation.iloc[validation_indices].reset_index(drop=True)
    test = data.iloc[test_indices].reset_index(drop=True)

    group_sets = [set(part["lesion_id"]) for part in (train, validation, test)]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Lesion leakage detected between data splits.")
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        absent = set(CLASS_TO_IDX) - set(part["dx"])
        if absent:
            raise ValueError(f"{name} split is missing classes: {', '.join(sorted(absent))}")
    return train, validation, test