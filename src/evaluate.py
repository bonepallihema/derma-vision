"""Evaluate the selected checkpoint once on the held-out lesion-grouped test split."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import HAM10000Dataset, split_manifest
from src.predict import DEFAULT_CHECKPOINT, load_model_bundle
from src.preprocess import CLASS_NAMES, DEFAULT_DATASET_DIR, PROJECT_ROOT, audit_dataset, save_dataset_audit


def evaluate(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    output_dir: Path = PROJECT_ROOT / "outputs",
    seed: int = 42,
    batch_size: int = 16,
    workers: int = 0,
) -> dict[str, object]:
    """Compute and save test metrics from actual checkpoint predictions."""
    if batch_size < 1:
        raise ValueError("Batch size must be a positive integer.")
    manifest, audit = audit_dataset(dataset_dir)
    _manifest_path, audit_path = save_dataset_audit(manifest, audit, output_dir)
    print(
        f"Dataset audit: {audit['matched_rows']} images matched; "
        f"{audit['missing_image_rows']} missing metadata records excluded; see {audit_path}"
    )
    _train, _validation, test_frame = split_manifest(manifest, seed=seed)
    bundle = load_model_bundle(checkpoint_path)
    device = bundle.device
    loader = DataLoader(
        HAM10000Dataset(test_frame, image_size=bundle.image_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )

    targets: list[int] = []
    predictions: list[int] = []
    bundle.model.eval()
    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="test"):
            logits = bundle.model(images.to(device, non_blocking=True))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    labels = list(range(len(CLASS_NAMES)))
    matrix = confusion_matrix(targets, predictions, labels=labels)
    metrics = classification_report(
        targets,
        predictions,
        labels=labels,
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = output_dir / "confusion_matrix.png"
    figure, axis = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axis,
    )
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("HAM10000 held-out test confusion matrix")
    figure.tight_layout()
    figure.savefig(matrix_path, dpi=160)
    plt.close(figure)

    report_path = output_dir / "evaluation_report.txt"
    report = classification_report(
        targets,
        predictions,
        labels=labels,
        target_names=list(CLASS_NAMES),
        zero_division=0,
    )
    report_path.write_text(
        "DermaVision AI — held-out test evaluation\n"
        "Metrics below are computed from the trained checkpoint and the held-out, "
        "lesion-grouped test split.\n\n"
        + report
        + f"\nConfusion matrix: {matrix_path}\n"
        + f"Test examples: {len(targets)}\n"
        + f"Checkpoint: {checkpoint_path}\n",
        encoding="utf-8",
    )
    result: dict[str, object] = {
        "accuracy": float(metrics["accuracy"]),
        "macro_precision": float(metrics["macro avg"]["precision"]),
        "macro_recall": float(metrics["macro avg"]["recall"]),
        "macro_f1": float(metrics["macro avg"]["f1-score"]),
        "weighted_f1": float(metrics["weighted avg"]["f1-score"]),
        "per_class": {name: metrics[name] for name in CLASS_NAMES},
        "test_examples": len(targets),
        "confusion_matrix": matrix.tolist(),
        "report_path": str(report_path),
        "confusion_matrix_path": str(matrix_path),
    }
    print(f"Test accuracy: {result['accuracy']:.4f}")
    print(f"Macro precision / recall / F1: {result['macro_precision']:.4f} / "
          f"{result['macro_recall']:.4f} / {result['macro_f1']:.4f}")
    print(f"Saved actual evaluation report: {report_path}")
    print(f"Saved confusion matrix: {matrix_path}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args.dataset_dir, args.checkpoint, args.output_dir, args.seed, args.batch_size, args.workers)