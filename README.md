# DermaVision AI

**Explainable Deep Learning for Skin Disease Classification**

## Abstract

DermaVision AI is a college-level educational research prototype that applies transfer learning with ResNet50 to dermoscopic images from HAM10000. It classifies images into the dataset's seven labels and uses Grad-CAM to visualize regions that influenced the model's top output. The project includes explicit dataset auditing, lesion-aware data splitting, class-imbalance handling, a held-out evaluation pipeline, and a Streamlit demonstration interface.

> **Important:** This prototype is not a medical diagnostic tool. Its category and softmax score do not establish or rule out a condition and must not guide treatment. Grad-CAM is approximate, not proof of disease. Consult a qualified dermatologist about medical concerns.

## Problem statement

Skin-lesion image datasets are useful for studying computer-vision methods, but a classifier can be misleading if data is split carelessly, classes are imbalanced, or output is presented as medical certainty. This project demonstrates a reproducible educational workflow with lesion-grouped splits, transparent missing-file reporting, held-out metrics, and an approximate visual explanation.

## Objectives

- Match HAM10000 metadata IDs to the already-downloaded local images and report missing files.
- Train a seven-class ResNet50 transfer-learning model with reproducible lesion-level splits.
- Evaluate the selected checkpoint only on held-out test data.
- Show a top class, uncalibrated model score, and Grad-CAM visualization in Streamlit.
- Provide image-specific visual measurements and a transparent explanation of the top-score comparison.
- Clearly communicate limitations and the non-diagnostic nature of the project.

## Dataset

The project expects the supplied local data:

- `dataset/HAM10000_images_part_1/`
- `dataset/HAM10000_images_part_2/`
- `dataset/HAM10000_metadata` (extensionless; parsed as comma- or tab-separated)

The dataset is not included in this repository. Place a locally obtained copy in the paths above before running preprocessing or training.

The current inspected copy has 10,015 metadata rows, 9,811 JPG files, and 204 metadata records with no matching image. The audit excludes those 204 rows from the matched manifest and records all missing IDs in `outputs/dataset_audit.json`. It does not alter or download the dataset. Matched image totals seen in the inspection were: akiec 327, bcc 503, bkl 1,076, df 113, mel 1,070, nv 6,582, vasc 140. The strong imbalance (especially the larger `nv` group) is handled during training using weighted cross-entropy and is also a limitation when interpreting per-class metrics.

| Label | General dataset-category description |
|---|---|
| `akiec` | Actinic keratoses and intraepithelial carcinoma |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis-like lesions |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevi |
| `vasc` | Vascular lesions |

These are dataset labels for research, not a medical interpretation of an uploaded photograph.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full beginner-oriented walkthrough and Mermaid diagrams.

```mermaid
flowchart LR
    A[HAM10000 local files] --> B[Audit and lesion-aware splits]
    B --> C[Train ResNet50]
    C --> D[Saved best checkpoint]
    U[User image] --> E[Shared preprocessing]
    D --> F[Prediction]
    E --> F
    F --> G[Top label and score]
    F --> H[Grad-CAM overlay]
    G --> I[Streamlit results]
    H --> I
```

## Project structure

```text
DermaVision-AI/
├── dataset/                 # Existing data; never changed by the code
├── models/                  # Checkpoint and label map created by training
├── src/
│   ├── preprocess.py        # Metadata/image audit and shared transforms
│   ├── dataset.py           # PyTorch dataset and lesion-aware splits
│   ├── model.py             # Shared ResNet50 construction
│   ├── train.py             # Training, checkpointing, and curves
│   ├── evaluate.py          # Held-out test metrics and confusion matrix
│   ├── predict.py           # Trained model loading and image prediction
│   └── gradcam.py           # Heatmap and overlay generation
├── frontend/app.py          # Streamlit dashboard
├── backend/app.py           # Optional FastAPI service
├── tests/                   # pytest checks
├── outputs/                 # Audits, plots, and evaluation results
├── requirements.txt
├── README.md
└── ARCHITECTURE.md
```

## Technologies

Python 3.10+ (tested in this workspace with Python 3.13), PyTorch, torchvision, pandas, scikit-learn, Pillow, NumPy, SciPy, Matplotlib, Seaborn, Streamlit, FastAPI, Uvicorn, and pytest.

## Installation (Windows PowerShell)

From the project root, activate the existing environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

PyTorch is CPU-only in the currently selected environment. The scripts use CUDA automatically if a CUDA-enabled PyTorch installation and compatible GPU are available; otherwise they use CPU.

## Preprocess and audit the local dataset

```powershell
python -m src.preprocess
```

This verifies IDs and image paths, prints matched counts per category and missing-image totals, and creates `outputs/dataset_manifest.csv` and `outputs/dataset_audit.json`. It does not alter the original dataset.

## Train the model

```powershell
python -m src.train --epochs 10 --batch-size 16
```

The first run may download official torchvision ResNet50 ImageNet weights (about 100 MB) if not already cached. Internet access is needed for that download. Training stops with an explanatory error if the official weights cannot be loaded; it will not silently train random weights. The default fine-tunes ResNet50's final convolutional block and the seven-class head. Add `--train-all-layers` for slower full fine-tuning.

Training uses the fixed seed 42, lesion-grouped stratified approximately 80/10/10 splits, inverse-frequency class-weighted loss, AdamW, validation monitoring, learning-rate reduction, and early stopping. The test split is not used for checkpoint selection. The best validation-loss checkpoint is saved to `models/skin_disease_model.pth`; the label mapping is saved to `models/label_mapping.json`. The actual training history and curves are written under `outputs/`.

The current workspace has a CPU-only PyTorch installation and 12 logical CPU cores. Training all 9,811 matched images with ResNet50 for up to 10 epochs is a long-running workload and may take hours depending on processor and available memory. **Training has not been started as part of project setup; get user approval before launching it.** Start with fewer epochs (for example `--epochs 2`) if you want a short first run, but those are still real training runs and produce results only after execution.

## Evaluate the trained checkpoint

After training completes:

```powershell
python -m src.evaluate --batch-size 16
```

The script loads the checkpoint, reconstructs the same deterministic lesion-grouped split, and calculates accuracy, macro/weighted precision-recall-F1, per-class performance, and a confusion matrix from actual held-out test predictions. It writes `outputs/evaluation_report.txt` and `outputs/confusion_matrix.png`. No metrics are bundled or fabricated in advance.

## Run the Streamlit application

After the checkpoint is available:

```powershell
streamlit run frontend/app.py
```

Upload a JPG, JPEG, PNG, or WebP dermoscopic image (up to 10 MB), preview it, then select **Analyze image**. The app displays the actual checkpoint's top category, softmax score, image-derived color/shape/symmetry/texture observations when the estimated region is reliable, the Grad-CAM overlay and its approximate overlap with that region, and the top three output scores. Unreliable visual segmentation is explicitly reported as unclear. The explanation does not claim that a measured pattern caused the category; this ResNet50 has no validated feature-to-class rule. Scores below an illustrative 60% threshold are marked as uncertain; this threshold is not clinically validated. If the checkpoint is missing, the UI explains how to train it.

## Optional FastAPI service

```powershell
uvicorn backend.app:app --reload
```

Open `http://127.0.0.1:8000/docs` to explore the API. `GET /health` reports checkpoint availability; `POST /predict` accepts an image upload and optionally returns a Grad-CAM overlay encoded as base64 PNG. The API is optional: Streamlit calls the shared Python prediction module directly so the local demo does not depend on a separate server.

## Tests

```powershell
python -m pytest -q
```

The dataset audit, split-leakage prevention, image handling, API error paths, and Grad-CAM math are testable without training. The real-image prediction integration test is explicitly skipped until a genuine trained checkpoint exists; no synthetic checkpoint or mock disease prediction is created.

## Expected output

After successful training and evaluation, files include:

- `models/skin_disease_model.pth` — trained best-validation checkpoint.
- `models/label_mapping.json` — class index mapping.
- `outputs/dataset_manifest.csv` and `outputs/dataset_audit.json` — matched and missing data audit.
- `outputs/training_history.csv` and `outputs/training_curves.png` — actual epoch history.
- `outputs/evaluation_report.txt` and `outputs/confusion_matrix.png` — actual held-out test evaluation.

Model weights, curves, and metrics do not exist until the corresponding operations have actually run.

## Limitations and medical disclaimer

This is an educational prototype, not a validated clinical device or diagnostic system. HAM10000 is a finite curated dataset with severe class imbalance, and performance may differ across skin tones, populations, capture devices, lighting, image quality, and clinical settings. A high softmax score is not calibrated medical certainty. Grad-CAM is approximate and can highlight irrelevant image features. Never use these outputs to diagnose, rule out disease, or choose treatment. Consult a qualified dermatologist for medical concerns.

## Future enhancements

- Validate on an independent external dataset and evaluate calibration and subgroup performance.
- Explore patient-level metadata only with appropriate privacy and leakage safeguards.
- Add model cards, data provenance, and explicit dataset license/usage notes.
- Compare class-weighted loss with other imbalance strategies using controlled experiments.
- Add stronger security, request limits, authentication, and deployment monitoring before any service is exposed publicly.