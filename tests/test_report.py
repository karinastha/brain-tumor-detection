from __future__ import annotations

import pytest

from brain_tumor_detection.evaluation.metrics import compute_metrics
from brain_tumor_detection.evaluation.report import select_best_model, write_comparison

Y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
SCORES = [0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.6, 0.55, 0.2, 0.1]


def test_markdown_columns_match_their_headers(tmp_path):
    metrics = compute_metrics(Y, SCORES, 0.5)
    results = {
        "demo": {
            "metrics": metrics,
            "confidence_intervals": {},
            "confidence_level": 0.95,
            "bootstrap_samples": 10,
            "validation_metrics": {},
            "n_test": len(Y),
        }
    }
    path = write_comparison(results, "demo", tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    header = next(line for line in lines if line.startswith("| Model"))
    row = next(line for line in lines if line.startswith("| demo"))
    columns = [c.strip() for c in header.strip("|").split("|")]
    cells = [c.strip() for c in row.strip("|").split("|")]
    by_header = dict(zip(columns, cells, strict=True))
    assert by_header["Sensitivity (recall)"] == f"{metrics['recall']:.3f}"
    assert by_header["Specificity"] == f"{metrics['specificity']:.3f}"
    assert by_header["Precision"] == f"{metrics['precision']:.3f}"
    assert by_header["Accuracy"] == f"{metrics['accuracy']:.3f}"
    assert by_header["FN"] == str(metrics["fn"]) and by_header["FP"] == str(metrics["fp"])


def test_unique_group_table_is_written_when_available(tmp_path):
    metrics = compute_metrics(Y, SCORES, 0.5)
    unique = compute_metrics(Y[:8], SCORES[:8], 0.5)
    results = {
        "demo": {
            "metrics": metrics,
            "metrics_unique_groups": unique,
            "confidence_intervals": {},
            "confidence_level": 0.95,
            "bootstrap_samples": 10,
            "validation_metrics": {},
            "n_test": len(Y),
        }
    }
    text = write_comparison(results, "demo", tmp_path).read_text(encoding="utf-8")
    assert "one image per duplicate group" in text
    assert f"| demo | {unique['n']} |" in text


def test_model_selection_uses_validation_auc_then_recall():
    val = {
        "a": {"roc_auc": 0.90, "recall": 0.80, "specificity": 0.9},
        "b": {"roc_auc": 0.90, "recall": 0.95, "specificity": 0.7},
        "c": {"roc_auc": 0.80, "recall": 1.00, "specificity": 1.0},
    }
    assert select_best_model(val) == "b"
    with pytest.raises(ValueError):
        select_best_model({})
