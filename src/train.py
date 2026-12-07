"""Train a lesion-aware HAM10000 ResNet50 transfer-learning classifier.

Example: ``python -m src.train --epochs 10 --batch-size 16``
Pretrained ImageNet weights are required by default; failed downloads stop
training rather than quietly using random initialization.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import HAM10000Dataset, split_manifest
from src.model import build_resnet50
from src.preprocess import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_DATASET_DIR,
    IMAGE_SIZE,
    PROJECT_ROOT,
    audit_dataset,
    save_dataset_audit,
)


def seed_everything(seed: int) -> None:
    """Set random-number generators so data splits and training are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loaders(
    dataset_dir: Path,
    seed: int,
    batch_size: int,
    image_size: int,
    workers: int,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, int]]:
    """Audit the dataset, make leakage-safe splits, and create batched loaders."""
    manifest, report = audit_dataset(dataset_dir)
    manifest_path, report_path = save_dataset_audit(manifest, report)
    print(
        f"Dataset audit: {report['metadata_rows']} metadata rows; "
        f"{report['matched_rows']} images matched; "
        f"{report['missing_image_rows']} missing image records excluded."
    )
    print("Available matched images by class:")
    for name, count in report["matched_class_counts"].items():
        print(f"  {name}: {count}")
    print(f"Full missing-image list: {report_path}")
    print(f"Matched manifest: {manifest_path}")

    train_frame, validation_frame, test_frame = split_manifest(manifest, seed=seed)
    print(
        "Lesion-grouped split sizes: "
        f"train={len(train_frame)}, validation={len(validation_frame)}, test={len(test_frame)}"
    )
    datasets = (
        HAM10000Dataset(train_frame, training=True, image_size=image_size),
        HAM10000Dataset(validation_frame, image_size=image_size),
        HAM10000Dataset(test_frame, image_size=image_size),
    )
    loader_options = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(datasets[0], shuffle=True, **loader_options)
    validation_loader = DataLoader(datasets[1], shuffle=False, **loader_options)
    test_loader = DataLoader(datasets[2], shuffle=False, **loader_options)
    return train_loader, validation_loader, test_loader, CLASS_TO_IDX.copy()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one training or validation pass and return mean loss and accuracy."""
    training = optimizer is not None
    model.train(training)
    # Keep frozen BatchNorm statistics fixed during the default partial fine-tune.
    if training:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d) and not any(
                parameter.requires_grad for parameter in module.parameters(recurse=False)
            ):
                module.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    progress = tqdm(loader, leave=False, desc="train" if training else "validation")
    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        count = labels.size(0)
        total_loss += loss.item() * count
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += count
        progress.set_postfix(loss=f"{total_loss / total_examples:.4f}")

    if total_examples == 0:
        raise ValueError("A data split produced no examples; check the metadata and split settings.")
    return total_loss / total_examples, total_correct / total_examples


def save_training_plot(history: list[dict[str, float]], output_path: Path) -> None:
    """Save the actual per-epoch training and validation measurements."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(item["epoch"]) for item in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [item["train_loss"] for item in history], label="Train")
    axes[0].plot(epochs, [item["validation_loss"] for item in history], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [item["train_accuracy"] for item in history], label="Train")
    axes[1].plot(epochs, [item["validation_accuracy"] for item in history], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def save_checkpoint_safely(checkpoint: dict[str, object], checkpoint_path: Path) -> None:
    """Atomically save a checkpoint, retrying transient Windows file locks."""
    temporary_path = checkpoint_path.with_name(
        f"{checkpoint_path.stem}.{uuid4().hex}.tmp"
    )
    torch.save(checkpoint, temporary_path)
    last_error: PermissionError | None = None
    try:
        for attempt in range(5):
            try:
                os.replace(temporary_path, checkpoint_path)
                return
            except PermissionError as error:
                last_error = error
                # Windows Defender/indexers can briefly hold a newly written file.
                if not temporary_path.exists() and checkpoint_path.exists():
                    return
                if attempt < 4:
                    time.sleep(1)
        raise RuntimeError(
            f"Could not replace {checkpoint_path} after 5 attempts. "
            "The previous checkpoint, if any, was left untouched."
        ) from last_error
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def train(args: argparse.Namespace) -> Path:
    """Train the model, checkpoint the best validation epoch, and save curves."""
    seed_everything(args.seed)
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 1:
        raise ValueError("Batch size, epochs, and patience must be positive integers.")
    if args.workers < 0:
        raise ValueError("Number of data-loader workers cannot be negative.")

    if not torch.cuda.is_available():
        torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    train_loader, validation_loader, _test_loader, class_to_idx = make_loaders(
        Path(args.dataset_dir), args.seed, args.batch_size, args.image_size,
        args.workers, device,
    )

    # This call downloads ImageNet weights if they are not cached. Fail clearly
    # instead of claiming transfer learning if the download is unavailable.
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / "skin_disease_model.pth"
    mapping_path = model_dir / "label_mapping.json"
    resume_checkpoint: dict[str, object] | None = None
    if args.resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume: checkpoint does not exist: {checkpoint_path}"
            )
        resume_checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        if resume_checkpoint.get("class_to_idx") != class_to_idx:
            raise ValueError("Cannot resume: checkpoint class mapping differs from the current dataset.")

    try:
        model = build_resnet50(num_classes=len(CLASS_NAMES), pretrained=resume_checkpoint is None)
    except Exception as error:
        raise RuntimeError(
            "Could not load pretrained ResNet50 ImageNet weights. Check internet access "
            "or place the official ResNet50 weights in the PyTorch cache, then retry. "
            "Training was stopped; random weights were not used."
        ) from error

    if not args.train_all_layers:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith(("layer4.", "fc."))
    model.to(device)
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"], strict=True)
        print(
            f"Resuming trained weights from epoch {resume_checkpoint.get('epoch', 0)}; "
            "the optimizer state is reinitialized."
        )

    counts = train_loader.dataset.manifest["label"].value_counts().reindex(
        range(len(CLASS_NAMES)), fill_value=0
    )
    if (counts == 0).any():
        raise ValueError("Training data lacks one or more classes; refusing to train an incomplete model.")
    class_weights = len(train_loader.dataset) / (len(CLASS_NAMES) * counts.to_numpy())
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    loss_function = nn.CrossEntropyLoss(weight=weight_tensor)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    history: list[dict[str, float]] = []
    start_epoch = 1
    best_loss = float("inf")
    best_epoch = 0
    if resume_checkpoint is not None:
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        best_loss = float(resume_checkpoint.get("validation_loss", float("inf")))
        best_epoch = int(resume_checkpoint.get("epoch", 0))
        if "train_loss" in resume_checkpoint and "train_accuracy" in resume_checkpoint:
            history.append(
                {
                    "epoch": float(best_epoch),
                    "train_loss": float(resume_checkpoint["train_loss"]),
                    "train_accuracy": float(resume_checkpoint["train_accuracy"]),
                    "validation_loss": best_loss,
                    "validation_accuracy": float(resume_checkpoint["validation_accuracy"]),
                }
            )
    epochs_without_improvement = 0

    if start_epoch > args.epochs:
        raise ValueError(
            f"Checkpoint is already at epoch {start_epoch - 1}; "
            f"--epochs must be greater than that to resume."
        )

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, loss_function, device, optimizer
        )
        validation_loss, validation_accuracy = run_epoch(
            model, validation_loader, loss_function, device
        )
        scheduler.step(validation_loss)
        metrics = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        }
        history.append(metrics)
        print(
            f"Epoch {epoch}/{args.epochs}: train loss={train_loss:.4f}, "
            f"train accuracy={train_accuracy:.4f}, validation loss={validation_loss:.4f}, "
            f"validation accuracy={validation_accuracy:.4f}"
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "class_to_idx": class_to_idx,
                "class_names": list(CLASS_NAMES),
                "image_size": args.image_size,
                "epoch": epoch,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "seed": args.seed,
                "pretrained": True,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
            }
            save_checkpoint_safely(checkpoint, checkpoint_path)
            mapping_path.write_text(
                json.dumps({str(index): name for name, index in class_to_idx.items()}, indent=2),
                encoding="utf-8",
            )
            print(f"Saved best validation checkpoint: {checkpoint_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {args.patience} epochs without validation-loss improvement.")
                break

        # Persist curves after every completed epoch so an intentional Ctrl+C
        # during the next epoch does not discard all training-history outputs.
        outputs_dir = model_dir.parent / "outputs"
        outputs_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(outputs_dir / "training_history.csv", index=False)
        save_training_plot(history, outputs_dir / "training_curves.png")

    print(f"Best validation epoch: {best_epoch} (loss={best_loss:.4f})")
    print("The held-out test set was not used for model selection.")
    return checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--resume", action="store_true",
        help="Continue from models/skin_disease_model.pth; --epochs is the final total epoch number.",
    )
    parser.add_argument(
        "--train-all-layers", action="store_true",
        help="Fine-tune the entire pretrained network (slower and more memory intensive).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())