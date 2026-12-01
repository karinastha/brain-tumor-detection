from __future__ import annotations

import numpy as np
import pytest

from brain_tumor_detection.evaluation.metrics import bootstrap_ci, compute_metrics, select_threshold


def test_compute_metrics_known_values():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.6, 0.4, 0.05])
    m = compute_metrics(y, scores, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 4)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["sensitivity"] == m["recall"]
    assert m["specificity"] == pytest.approx(4 / 5)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["false_negative_rate"] == pytest.approx(1 / 3)
    assert m["false_positive_rate"] == pytest.approx(1 / 5)
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert 0.5 < m["roc_auc"] <= 1.0


def test_single_class_gives_no_auc():
    m = compute_metrics(np.zeros(4), np.array([0.1, 0.2, 0.3, 0.4]))
    assert m["roc_auc"] is None and m["recall"] == 0.0


def test_youden_threshold_separates_classes():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.05, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 0.95])
    thr = select_threshold(y, scores, "youden")
    assert 0.3 < thr <= 0.7
    m = compute_metrics(y, scores, thr)
    assert m["recall"] == 1.0 and m["specificity"] == 1.0


def test_f2_prefers_recall_and_fixed_is_respected():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.45, 0.4, 0.8, 0.9])
    assert select_threshold(y, scores, "f2") <= 0.45
    assert select_threshold(y, scores, "fixed", fixed=0.33) == 0.33
    with pytest.raises(ValueError):
        select_threshold(y, scores, "magic")


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = np.array([0] * 40 + [1] * 40)
    scores = np.clip(y * 0.3 + rng.normal(0.35, 0.2, 80), 0, 1)
    point = compute_metrics(y, scores, 0.5)
    ci = bootstrap_ci(y, scores, 0.5, n_boot=200, seed=1)
    for name in ("accuracy", "recall", "specificity", "roc_auc"):
        low, high = ci[name]
        assert low <= point[name] <= high
    assert bootstrap_ci(np.zeros(5), np.zeros(5), 0.5) == {}
