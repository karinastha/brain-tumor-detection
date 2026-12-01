# Brain Tumor Detection from MRI Images

A reproducible, modular deep-learning project that classifies brain MRI slices as **tumor detected** or **no tumor detected**. It compares a custom CNN with VGG16 transfer learning, explains predictions with Grad-CAM and serves them through a Flask app and JSON API.

> **Research and educational use only.** This is not a medical device, has not been clinically validated and is not a substitute for a qualified medical professional. See the [model card](docs/MODEL_CARD.md) and [known limitations](#known-limitations).

The project reimplements and critically extends the Kaggle notebook
[Brain Tumor Detection v1.0 | CNN, VGG-16](https://www.kaggle.com/code/ruslankl/brain-tumor-detection-v1-0-cnn-vgg-16) (R. Klymentiev, 2019). Its methodology issues and how this repository addresses them are listed in [TASKS.md](TASKS.md).

## Contents

- [Problem statement and objectives](#problem-statement-and-objectives)
- [Dataset](#dataset)
- [Results](#results)
- [Architecture](#architecture)
- [Directory structure](#directory-structure)
- [Installation](#installation)
- [Usage](#usage) (data, training, evaluation, prediction, tuning, Flask app, API, Docker)
- [Testing and quality](#testing-and-quality)
- [Known limitations](#known-limitations)
- [Future improvements](#future-improvements)
- [References](#references)

## Problem statement and objectives

Given a 2-D brain MRI slice, predict whether a tumor is present (binary classification). Objectives:

1. A custom CNN trained from scratch.
2. VGG16 transfer learning (feature extraction, then fine-tuning).
3. A systematic comparison with sensitivity, specificity, ROC/PR curves and confidence intervals.
4. Grad-CAM visualisations of what influenced each prediction.
5. Reproducible pipelines (config-driven, seeded, MLflow-tracked) and a Flask application.
6. An extensible design (the class list is configuration, so multiclass tumor classification can be added).

## Dataset

| | |
|---|---|
| Name | *Brain MRI Images for Brain Tumor Detection* |
| Source | Kaggle, `navoneel/brain-mri-images-for-brain-tumor-detection` ([page](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)) |
| Content | 253 MRI slices: 155 `yes` (tumor), 98 `no` |
| Formats | 245 JPEG, 8 PNG; 184 distinct sizes (150-1920 px) |
| Licence / provenance | The uploader states no explicit licence and gives no information on the original source, scanners or patient consent. Check the dataset page before redistributing. Images are **not** included in this repository (`.gitignore`). |

Findings from the automated validation and EDA ([notebook 01](notebooks/01_exploratory_data_analysis.ipynb)):

- The Kaggle archive stores every image **twice**; ingestion extracts one copy.
- 25 byte-identical duplicates and 77 images in 33 duplicate/near-duplicate groups. An order-based split like the reference notebook's would put 17 of those groups across several splits (leakage). This project keeps groups together.
- Metadata alone (size, file size, intensity...) predicts the label with AUC 0.84, a shortcut risk.
- No patient identifiers exist, so patient-level splitting is impossible.

## Results

Trained on CPU (Intel i5-1135G7, TensorFlow 2.21 / Keras 3.15, seed 42). Splits are stratified and duplicate-aware: 180 train / 36 validation / 37 test images. Decision thresholds were chosen on the validation split only (Youden's J). The test split was used once, for the final report.

**Held-out test set (37 images; 23 tumor, 14 normal)**, 95 % stratified-bootstrap intervals in brackets:

| Model | Accuracy | Sensitivity | Specificity | ROC-AUC | PR-AUC | FN | FP |
|---|---|---|---|---|---|---|---|
| Custom CNN | 0.784 [0.649, 0.919] | 0.913 [0.783, 1.000] | 0.571 [0.357, 0.857] | 0.758 [0.562, 0.929] | 0.780 | 2 | 6 |
| VGG16 (feature extraction) | 0.811 [0.676, 0.919] | 0.870 [0.739, 1.000] | 0.714 [0.500, 0.929] | 0.891 [0.776, 0.975] | 0.945 | 3 | 4 |

Validation ROC-AUC was 0.75 (CNN) and 0.98 (VGG16); the gap to the test scores shows how optimistic a 36-image validation set is. VGG16 was selected using validation metrics. Fine-tuning the last VGG16 block did not improve validation loss, so the stage-1 weights were kept (see `artifacts/models/vgg16/metadata.json`). Two of the three VGG16 false negatives are the same slice; with one image per duplicate group both models miss 2 tumors (full table in `artifacts/reports/model_comparison.md`, produced by `scripts/evaluate.py`).

These numbers come from tiny, single-source data and wide intervals: treat the ranking as suggestive, not conclusive, and the absolute performance as an optimistic estimate.

Plots (generated into `artifacts/plots/`): training curves, ROC and precision-recall curves, confusion matrices, misclassified-image grids, and Grad-CAM overlays (`*_gradcam_val.png`, written by notebooks 03/04).

## Architecture

```mermaid
flowchart LR
    A[Kaggle API / local archive] --> B[Ingestion<br/>safe extract, provenance]
    B --> C[Validation<br/>corrupt files, duplicates, stats]
    C --> D[Preprocessing<br/>RGB, crop with fallback,<br/>pad, resize 224]
    D --> E[Group-aware stratified split<br/>train / val / test]
    E --> F[tf.data pipelines<br/>augmentation on train only]
    F --> G1[Custom CNN]
    F --> G2[VGG16 two-stage]
    G1 --> H[Artifacts: .keras, metadata.json,<br/>threshold from validation]
    G2 --> H
    H --> I[Evaluation on test<br/>metrics, CIs, plots]
    H --> J[Inference pipeline<br/>+ Grad-CAM]
    J --> K[CLI predict]
    J --> L[Flask app / JSON API]
    F -.-> M[(MLflow)]
    I -.-> M
```

Design decisions worth knowing:

- **Normalisation lives inside each model** (`Rescaling` for the CNN, an exact VGG16 "caffe" preprocessing layer for VGG16, verified against `keras.applications.vgg16.preprocess_input`). Pipelines always carry raw 0-255 pixels, which makes training/inference mismatches impossible.
- **Crop is configurable with a safe fallback** (`preprocessing.crop`). The extreme-point/contour crop from the reference is kept because margins differ by image; regions smaller than `min_area_ratio` are rejected. Images are padded to a square instead of stretched.
- **Thresholds are validation-only** and stored with each model (`metadata.json`), together with label mapping, preprocessing settings and the dataset fingerprint.
- **Model choice uses validation metrics** (ROC-AUC, then sensitivity, then specificity), never test accuracy alone.

## Directory structure

```
.
├── app/                    Flask app (factory, routes, templates, static)
├── artifacts/              models/, metrics/, plots/, reports/ (generated, git-ignored)
├── configs/config.yaml     all settings
├── data/                   raw/, processed/, splits/ (generated, git-ignored)
├── docs/MODEL_CARD.md
├── notebooks/              01 EDA, 02 preprocessing, 03 CNN, 04 VGG16, 05 comparison
├── scripts/                download_data, preprocess, train, tune, evaluate, predict
├── src/brain_tumor_detection/
│   ├── config.py, logger.py, cli.py, utils.py
│   ├── data/               ingestion, validation, preprocessing, dataset
│   ├── models/             cnn, vgg16, layers
│   ├── pipelines/          training, tuning, tracking (MLflow), inference
│   ├── evaluation/         metrics, visualization, report
│   └── explainability/     gradcam
├── tests/                  pytest suite (synthetic data only)
├── Dockerfile, run.py, pyproject.toml, requirements*.txt, TASKS.md
```

## Installation

Requires Python 3.10-3.12 (developed on 3.11). TensorFlow has no native-Windows GPU support; training runs on CPU there (use WSL2 for a GPU).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Copy `.env.example` to `.env` if you want to set any environment variables (none are required).

## Usage

### 1. Get the data

```bash
python scripts/download_data.py                      # Kaggle REST API; works anonymously for this public dataset
python scripts/download_data.py --source local --path path/to/archive.zip   # manual download
python scripts/preprocess.py                         # validate, preprocess, split
```

Credentials are optional. If you have them, set `KAGGLE_USERNAME` and `KAGGLE_KEY` (or `KAGGLE_API_TOKEN`) or create `~/.kaggle/kaggle.json`; they are only used for the download request and are never logged or stored. If the download is blocked, fetch the archive manually from the dataset page and use `--source local`.

`preprocess.py` writes `data/processed/manifest.csv` (per-image size, format, hashes, quality, duplicate group), `dataset_metadata.json` (summary and fingerprint) and `data/splits/splits.csv`.

### 2. Train

```bash
python scripts/train.py --smoke --model cnn          # quick end-to-end check (tiny subset, 1 epoch)
python scripts/train.py --model cnn
python scripts/train.py --model vgg16
python scripts/train.py --model all --set training.epochs=20 --no-mlflow
```

Models are written to `artifacts/models/<name>/` (`model.keras`, `metadata.json`, `history.csv`). Any config value can be overridden with `--set section.key=value` or the environment (`BTD__TRAINING__EPOCHS=20`). On the CPU used here, the final CNN run took about 22 minutes and the VGG16 run about 15 minutes.

Experiments are tracked with MLflow (SQLite store in `mlruns/`): parameters, dataset fingerprint, per-epoch metrics, duration and model artifacts. Browse them with `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

Optional random-search tuning (validation data only, never the test set):

```bash
python scripts/tune.py --model vgg16 --trials 6
```

### 3. Evaluate

```bash
python scripts/evaluate.py                # all trained models, writes artifacts/{metrics,plots,reports}
```

### 4. Predict (CLI)

```bash
python scripts/predict.py --image path/to/mri.jpg --model vgg16 --explain
```

Prints JSON (class, score, threshold, model version) and, with `--explain`, saves a Grad-CAM overlay.

### 5. Flask app and API

```bash
python run.py --debug         # development, http://127.0.0.1:5000
python run.py                 # production-style server (waitress)
```

Environment variables: `BTD_MODELS_DIR`, `BTD_MAX_UPLOAD_MB` (default 8), `BTD_DEFAULT_MODEL`, `BTD_LOG_LEVEL`, `BTD_HOST`, `BTD_PORT`.

| Endpoint | Description |
|---|---|
| `GET /` | Upload page: preview, model selection, score bar, Grad-CAM |
| `GET /models` | Model information page |
| `GET /health` | `{"status": "ok", "models_available": [...]}` |
| `GET /api/models` | Metadata and validation metrics of each model |
| `POST /api/predict` | `multipart/form-data`: `file` (JPEG/PNG, required), `model`, `explain` (`true`/`false`), `threshold` (0-1) |

```bash
curl -F file=@scan.jpg -F model=vgg16 -F explain=true http://127.0.0.1:5000/api/predict
```

```json
{
  "predicted_class": "yes",
  "tumor_detected": true,
  "score": 0.9965,
  "threshold": 0.6362,
  "model": {"name": "vgg16", "version": "0.1.0+20261127082631"},
  "score_note": "Scores come from an uncalibrated sigmoid output ...",
  "explainability": {"method": "grad-cam", "layer": "block5_conv3",
                     "overlay_png_base64": "...", "input_png_base64": "...", "note": "..."}
}
```

Errors are JSON: `400` (missing file/bad parameter), `404` (unknown model), `413` (too large), `422` (not a valid image), `503` (no model available). Uploads are validated (extension, real image format, pixel limit), processed in memory and **never written to disk**.

### 6. Docker

```bash
docker build -t brain-tumor-detection .
docker run --rm -p 5000:5000 -v "$(pwd)/artifacts/models:/srv/app/artifacts/models:ro" brain-tumor-detection
```

The image runs as a non-root user, serves with waitress and has a `/health` health check. Trained models are mounted (or copied) into `artifacts/models`.

## Testing and quality

```bash
python -m pytest                 # unit + integration tests, synthetic data only (no download needed)
ruff check .
black --check .
```

GitHub Actions (`.github/workflows/ci.yml`) installs the package, runs Ruff, Black and Pytest, and builds the Docker image. It never trains models.

## Known limitations

- 253 images from a single, poorly documented source; no patient, scanner or sequence information. Slices from one patient may appear in different splits, so test scores can be optimistic.
- Test set of 37 images: confidence intervals are wide and model differences are not statistically conclusive.
- Metadata alone predicts the label (AUC 0.84), so models may exploit acquisition artefacts. No external validation was performed.
- Output scores are uncalibrated; Grad-CAM shows influential regions, not tumor boundaries.
- Binary, slice-level classification of 2-D images only; no tumor type, grade or location.
- CPU-only training in this environment; hyperparameters were not extensively tuned.

## Future improvements

- Validate on an independent multi-centre dataset (e.g. the 4-class Brain Tumor MRI dataset) and extend to glioma / meningioma / pituitary / no-tumor classification.
- Patient-level splits and cross-validation when identifiers are available; probability calibration.
- Stronger backbones (EfficientNet, ResNet, ViT) and sequence-aware inputs.
- Segmentation-based localisation instead of Grad-CAM.

## References

- R. Klymentiev, *Brain Tumor Detection v1.0 | CNN, VGG-16*, Kaggle notebook (2019).
- N. Chakrabarty (Kaggle user `navoneel`), *Brain MRI Images for Brain Tumor Detection*, Kaggle dataset.
- K. Simonyan, A. Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*, ICLR 2015.
- R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- A. Rosebrock, *Finding extreme points in contours with OpenCV* (pyimagesearch, 2016).
