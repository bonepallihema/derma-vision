# DermaVision AI — Architecture Guide

## A. Overall architecture

DermaVision AI is an educational image-classification prototype. Its shared Python modules are used by both the Streamlit dashboard and the optional FastAPI service. A trained ResNet50 checkpoint is required for real predictions; the application reports a clear error rather than substituting a made-up result when that checkpoint is absent.

```mermaid
flowchart LR
    D[Local HAM10000 metadata and images] --> A[Audit IDs and missing files]
    A --> S[Lesion-grouped stratified splits]
    S --> T[ResNet50 training]
    T --> C[Best validation checkpoint and label map]
    U[Uploaded image] --> P[Shared RGB resize and normalization]
    C --> I[Prediction module]
    P --> I
    I --> R[Top category and uncalibrated score]
    I --> G[Grad-CAM on final ResNet block]
    R --> W[Streamlit dashboard]
    G --> W
    I --> F[Optional FastAPI endpoint]
```

## B. Dataset pipeline

1. Read the extensionless `dataset/HAM10000_metadata` file, letting pandas detect whether it is comma- or tab-separated.
2. Index `.jpg` files in both image-part directories by their `ISIC_...` image ID.
3. Join the metadata `image_id` to the filename and check that all labels are among `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, and `vasc`.
4. Report missing rows and IDs in `outputs/dataset_audit.json`; write matched rows to `outputs/dataset_manifest.csv`. Missing images are excluded, explicitly counted, and never removed from the original dataset.
5. Make reproducible train, validation, and test splits with `StratifiedGroupKFold`, grouping by `lesion_id` so photos of the same lesion do not cross split boundaries. The split is approximately 80%/10%/10%; grouping and class stratification can make the exact proportions vary slightly.

## C. Model architecture

The model starts with torchvision ResNet50 and its official ImageNet weights. The original 1,000-output fully connected layer is replaced with seven outputs. ResNet's convolutional blocks create features; global average pooling and the final linear layer produce seven class logits. The default training strategy fine-tunes the final convolutional block and new classifier while retaining the earlier pretrained features. `--train-all-layers` enables full fine-tuning.

```mermaid
flowchart LR
    A[RGB image] --> B[Resize 224 x 224]
    B --> C[ImageNet normalization]
    C --> D[ResNet50 convolutional features]
    D --> E[Global average pooling]
    E --> F[7-output linear layer]
    F --> G[Softmax scores]
    G --> H[Top category]
```

The probability-like confidence displayed is the top softmax score. It is not calibrated and must not be interpreted as diagnostic certainty.

## D. Training pipeline

`src.train` audits local files, prints matched counts per class, saves the audit, creates the lesion-aware splits, and builds PyTorch data loaders. Training images have random horizontal/vertical flips and small rotations; validation and test images are not augmented. All images are resized and normalized using the same ImageNet statistics. Weighted cross-entropy compensates for class imbalance. Validation loss selects the checkpoint; validation accuracy is also recorded. A learning-rate scheduler and patience-based early stopping reduce wasted epochs. The held-out test data is not used to select a checkpoint.

If torchvision cannot obtain the official pretrained weights, training stops with an error. It does not silently continue with random initialization. The best checkpoint is written to `models/skin_disease_model.pth`, and its label mapping to `models/label_mapping.json`.

## E. Prediction pipeline

`src.predict` loads the checkpoint with `weights_only=True`, validates the seven-class mapping, rebuilds the matching ResNet50 architecture, and restores the trained parameters. It opens an uploaded image as RGB, applies the same deterministic resize/normalization as evaluation, runs a forward pass, and returns the top category, its score, all class scores, and an uncertainty flag. Invalid images and missing/corrupt checkpoints produce explicit errors.

## F. Grad-CAM pipeline

`src.gradcam` registers a forward hook on ResNet50's last convolutional block (`layer4[-1]`). For the selected category, it backpropagates the output score, averages the feature gradients spatially to obtain channel weights, and combines those weights with the feature activations. The resulting map is resized, normalized, colorized, and blended over the original image. It is an approximate view of image regions that influenced this particular model output—not proof of a disease and not a clinical explanation.

## F2. Image-specific explanation pipeline

`src.explanation` analyzes the actual uploaded pixels using a conservative, center-region foreground heuristic. If the boundary estimate is sufficiently centered and distinct from the image edges, it reports broad pixel-color proportions, approximate bounding shape, mask symmetry, grayscale contrast, and a segmentation-dependent outline proxy. It reports characteristics as unclear when the image does not support a reliable estimate. It also compares the hottest 15% of the current image's Grad-CAM map with the estimated region and reports their measured overlap. These are computer-vision observations, not clinical findings.

The explanation builder compares actual output scores, lists the top three labels, and explicitly avoids assigning a causal reason to an individual class. ResNet50 does not provide a validated rule such as “this border feature caused this class”; Grad-CAM is approximate and highlights activation influence only. The interface separates pixel observations, model scores, Grad-CAM, and cautious inference instead of presenting prose as the model's exact internal reasoning. No external vision-language service or API key is used.

## G. Frontend and backend integration

- **Streamlit (`frontend/app.py`)** directly calls `src.predict` and `src.gradcam`. This keeps the local demonstration simple and avoids unnecessary network/API setup.
- **FastAPI (`backend/app.py`)** is an optional REST interface for demonstrating a service boundary or connecting a separate client. `/health` reports whether a checkpoint exists. `/predict` accepts an image and returns category, score, uncertainty, and optionally a base64 Grad-CAM overlay. Both interfaces use the same model-loading and image-processing functions.

## H. Upload-to-results data flow

```mermaid
flowchart TD
    A[User selects image] --> B[File and image validation]
    B --> C[RGB conversion, resize, normalization]
    C --> D[Trained ResNet50 forward pass]
    D --> E[Top category and score]
    D --> F[Grad-CAM backward pass]
    F --> G[Colored heatmap over original image]
    E --> H[Streamlit results and educational context]
    G --> H
    H --> I[Limitations and medical disclaimer]
```

## I. Python file guide

| File | Responsibility |
|---|---|
| `src/__init__.py` | Marks `src` as a Python package. |
| `src/preprocess.py` | Metadata parsing, image-ID audit, manifest/report writing, RGB loading, and shared transforms. |
| `src/dataset.py` | PyTorch dataset and deterministic lesion-grouped stratified splits. |
| `src/model.py` | Common ResNet50 construction for training and loading. |
| `src/train.py` | Reproducible transfer learning, class weighting, validation, early stopping, checkpoint, and training curves. |
| `src/evaluate.py` | Held-out test metrics, per-class report, and confusion matrix. |
| `src/predict.py` | Safe trained-checkpoint loading and single-image predictions. |
| `src/gradcam.py` | Grad-CAM calculation, colored map, and image overlay. |
| `src/explanation.py` | Image-derived observations, mask/Grad-CAM overlap, top-score comparison, and cautious explanation text. |
| `frontend/app.py` | Streamlit user interface and safety messaging. |
| `backend/app.py` | Optional FastAPI health and prediction endpoints. |
| `tests/` | Dataset, preprocessing, missing-checkpoint, API, and Grad-CAM mechanics tests. |

## J. Technologies and reasons

- **Python** — readable general-purpose implementation language.
- **PyTorch and torchvision** — model training, pretrained ResNet50, tensor transforms, and device handling.
- **Pandas and scikit-learn** — metadata parsing, stratified grouped splits, and evaluation metrics.
- **Pillow, NumPy, SciPy, Matplotlib, and Seaborn** — image reading, coarse image-region measurements, and plots/heatmap rendering.
- **Streamlit** — quick interactive local research demonstration.
- **FastAPI** — optional API boundary using the same inference functions.
- **pytest** — repeatable unit and integration checks.

## K. Beginner presentation summary

HAM10000 provides example dermoscopic images with seven research labels. The project first checks that each metadata ID has an actual image. It keeps all images of one lesion in the same data split, so the model cannot train on one photo of a lesion and be tested on another photo of that same lesion. ResNet50 already learned general image patterns from ImageNet, so transfer learning adapts those useful features to these seven labels. When a user uploads an image, the app resizes and normalizes it, asks the saved model for class scores, then uses Grad-CAM to visualize image regions that contributed to the top score. The result is only an educational model output; a dermatologist must assess real health concerns.