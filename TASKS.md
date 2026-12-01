# TASKS

Status legend: ✅ done · 🔄 in progress · ⏳ pending · ⛔ blocked

## Environment (inspected)

- Windows, Python 3.11.2, 7.7 GB RAM, i5-1135G7 (CPU only; `nvidia-smi` reports the GPU as lost and native Windows TF has no GPU support anyway).
- No Kaggle credentials present. The dataset is public and downloadable anonymously through the Kaggle REST endpoint; credentials are used automatically if provided.
- Docker 29.x is installed.

## Reference notebook analysis (ruslankl, "Brain Tumor Detection v1.0 | CNN, VGG-16")

- **Dataset**: Kaggle `navoneel/brain-mri-images-for-brain-tumor-detection`, 253 JPEG/PNG slices (98 `no`, 155 `yes`). The archive stores every image twice (`brain_tumor_dataset/` and top-level `yes/`,`no/`); ingestion extracts only one copy.
- **Pipeline**: split by file order (first 5 per class = test, next 80 % = train, rest = val) -> contour/extreme-point crop -> resize to 224 -> VGG16 `preprocess_input`; generator augmentation; frozen VGG16 + Flatten + Dropout(0.5) + sigmoid; RMSprop 1e-4, 30 epochs, early stopping on `val_acc`.
- **Reported**: ~88 % validation, ~80 % test on a **10-image** test set.
- **Weaknesses found**
  - Test set of 10 images: accuracy estimates are meaningless (a single image = 10 pp).
  - Split by directory order, not shuffled/stratified, no duplicate or near-duplicate control, no patient IDs (several slices of one patient can land in different splits).
  - Early stopping and model selection on the same validation set that is reported (optimistic).
  - Only accuracy reported; no sensitivity/specificity/AUC, no threshold selection, no uncertainty.
  - Crop uses the largest contour without fallback; `add_pixels` slicing can go negative (wraps around).
  - Two different pipelines mixed: `preprocess_input` on cropped arrays for evaluation, `flow_from_directory` re-reads saved crops for training (and `val_acc` key breaks on modern Keras).
  - Brightness augmentation with `preprocess_input` applied after; aspect ratio distorted by stretching.
  - `Flatten` head on a 7x7x512 map (25k inputs) is heavily over-parameterised for ~190 images; no fine-tuning stage.
  - Misclassified plot indexes `y_val` instead of `y_test`.
- **Improvements implemented here**: dedup-aware stratified grouped split, 70/15/15, validation-only threshold selection, in-model normalisation (single source of truth), configurable crop with fallback, pad-to-square, GAP head, two-stage VGG16 fine-tuning, full metric suite + bootstrap CIs, Grad-CAM, model metadata, tests.

## Roadmap

| # | Phase | Status |
|---|-------|--------|
| 1 | Inspect repository and system | ✅ |
| 2 | Analyse reference notebook | ✅ |
| 3 | Roadmap / TASKS.md | ✅ |
| 4 | Project structure | ✅ |
| 5 | Virtual environment + dependencies | 🔄 |
| 6 | Dataset ingestion + validation | 🔄 |
| 7 | EDA notebook | ⏳ |
| 8 | Preprocessing + splitting | 🔄 |
| 9 | Custom CNN | 🔄 |
| 10 | VGG16 transfer learning | 🔄 |
| 11 | Training pipeline (+ MLflow, tuning) | 🔄 |
| 12 | Smoke tests | ⏳ |
| 13 | Train models | ⏳ |
| 14 | Evaluate + compare | ⏳ |
| 15 | Grad-CAM | 🔄 |
| 16 | Inference pipeline + CLI | 🔄 |
| 17 | Flask app | 🔄 |
| 18 | Tests | 🔄 |
| 19 | Docker + GitHub Actions | 🔄 |
| 20 | Documentation + model card | ⏳ |
| 21 | Final review | ⏳ |

(🔄 = code written, not yet executed/verified.)
