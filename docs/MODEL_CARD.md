# Model card: brain tumor MRI classifiers

## Summary

Two binary image classifiers (`cnn`, `vgg16`) that output a score for "tumor present" on a single 2-D brain MRI slice. **Research and educational prototypes only.**

| | Custom CNN | VGG16 transfer learning |
|---|---|---|
| Architecture | 4 x (Conv-BN-ReLU x2, MaxPool, SpatialDropout), GAP, Dense 64, sigmoid; 593k parameters | ImageNet VGG16 backbone, GAP, Dense 128, Dropout 0.5, sigmoid; 14.8M parameters (65.8k trained in the selected stage) |
| Input | 224 x 224 RGB, raw 0-255 (normalisation inside the model) | same; official VGG16 preprocessing inside the model |
| Training | Adam 1e-3, batch 16, early stopping on validation loss, class weights, augmentation | Stage 1: head only, Adam 1e-3. Stage 2 (last block, lr 1e-5) did not improve validation loss and was discarded |
| Decision threshold | 0.585 (Youden J on validation) | 0.636 (Youden J on validation) |
| Version / artefacts | `artifacts/models/cnn/` | `artifacts/models/vgg16/` (each with `metadata.json`) |

## Intended use

- Learning, demonstration and experimentation with medical-imaging deep learning, Grad-CAM and MLOps practices.
- Benchmarking ideas on a small public dataset.

## Out-of-scope and inappropriate uses

- Any clinical, diagnostic, screening or treatment decision; triage of real patients.
- Use on other modalities, sequences, body parts, 3-D volumes, paediatric populations or scanners not represented in the training data.
- Interpreting scores as probabilities, or Grad-CAM as tumor segmentation.
- Claiming performance beyond what is reported here without independent external validation.

## Training data

*Brain MRI Images for Brain Tumor Detection* (Kaggle, `navoneel`): 253 slices, 155 tumor / 98 no tumor. Source institutions, scanners, MRI sequences, patient demographics and consent are not documented; no patient identifiers are available. Duplicates: 25 byte-identical files and 77 images in 33 duplicate/near-duplicate groups (kept together in a single split). Split: 180 train / 36 validation / 37 test, stratified by label, seed 42.

## Evaluation (held-out test set, 37 images: 23 tumor, 14 normal)

| Metric | Custom CNN | VGG16 |
|---|---|---|
| Accuracy | 0.784 | 0.811 |
| Sensitivity (recall) | 0.913 | 0.870 |
| Specificity | 0.571 | 0.714 |
| Precision | 0.778 | 0.833 |
| F1 | 0.840 | 0.851 |
| ROC-AUC | 0.758 | 0.891 |
| PR-AUC | 0.780 | 0.945 |
| False negatives / false positives | 2 / 6 | 3 / 4 |

95 % bootstrap intervals, validation metrics, a duplicate-collapsed variant (30 images) and curves are in `artifacts/reports/model_comparison.md`, `artifacts/metrics/` and `artifacts/plots/`. Validation ROC-AUC was 0.75 (CNN) and 0.98 (VGG16). All numbers were produced by `scripts/train.py` and `scripts/evaluate.py`; thresholds were never tuned on the test set.

## Limitations, biases and risks

- **Small and single-source:** with 37 test images the intervals are about +-0.12; the CNN and VGG16 results are not statistically distinguishable on most metrics. Validation (36 images) was optimistic relative to test.
- **Shortcut learning risk:** metadata alone (image size, file size, intensity, sharpness, margins) predicts the label with grouped-CV AUC 0.84. The models may use acquisition artefacts; cropping and resizing mitigate but do not eliminate this.
- **No patient-level separation:** slices from one patient may fall into different splits.
- **False negatives:** missed tumors are the costlier error. Sensitivity of 0.87-0.91 means roughly 1 in 10 tumor slices are missed; many healthy slices are flagged (specificity 0.57-0.71).
- **Uncalibrated scores**, no uncertainty estimate for single predictions, and no out-of-distribution detection (non-brain images are scored like any other).
- **Explainability:** Grad-CAM highlights influential regions only; it is not a segmentation and has no clinically validated localisation accuracy.
- Demographic fairness cannot be assessed (no demographic data).

## Ethical considerations

Do not upload identifiable patient data to the demo application. The application processes uploads in memory and does not store them. Any real use would require regulatory review, clinical validation on representative external data and human oversight.
