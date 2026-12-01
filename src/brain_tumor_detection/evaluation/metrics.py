"""Classification metrics, threshold selection and bootstrap confidence intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

METRIC_NAMES = [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "pr_auc",
    "false_positive_rate",
    "false_negative_rate",
]


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def compute_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    """Binary metrics. Positive class (tumor) = 1. ``recall`` is the same as sensitivity."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float).ravel()
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    both_classes = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": _safe_div(tp + tn, len(y_true)),
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "specificity": _safe_div(tn, tn + fp),
        "f1": _safe_div(2 * precision * recall, precision + recall),
        "roc_auc": float(roc_auc_score(y_true, scores)) if both_classes else None,
        "pr_auc": float(average_precision_score(y_true, scores)) if both_classes else None,
        "brier_score": float(brier_score_loss(y_true, scores)),
        "false_positive_rate": _safe_div(fp, fp + tn),
        "false_negative_rate": _safe_div(fn, fn + tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_threshold(
    y_true: np.ndarray, scores: np.ndarray, strategy: str = "youden", fixed: float = 0.5
) -> float:
    """Choose a decision threshold. Must be called with *validation* data only.

    ``youden`` maximises sensitivity + specificity - 1; ``f2`` maximises the F-beta score with
    beta=2 (recall weighted above precision, because missed tumors are costlier); ``fixed``
    returns ``fixed``.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float).ravel()
    if strategy == "fixed" or len(np.unique(y_true)) < 2:
        return float(fixed)
    if strategy == "youden":
        fpr, tpr, thresholds = roc_curve(y_true, scores)
        j = tpr - fpr
        finite = np.isfinite(thresholds)
        best = np.flatnonzero(finite & (j == j[finite].max()))
        # Among equally good points prefer the one closest to 0.5 for stability.
        idx = best[np.argmin(np.abs(thresholds[best] - 0.5))]
        return float(thresholds[idx])
    if strategy == "f2":
        precision, recall, thresholds = precision_recall_curve(y_true, scores)
        precision, recall = precision[:-1], recall[:-1]
        denom = 4 * precision + recall
        f2 = np.divide(5 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
        best = np.flatnonzero(f2 == f2.max())
        idx = best[np.argmin(np.abs(thresholds[best] - 0.5))]
        return float(thresholds[idx])
    raise ValueError(f"Unknown threshold strategy: {strategy}")


def bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Stratified percentile bootstrap confidence intervals for the main metrics."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    if len(pos) == 0 or len(neg) == 0:
        return {}
    samples: dict[str, list[float]] = {name: [] for name in METRIC_NAMES}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        m = compute_metrics(y_true[idx], scores[idx], threshold)
        for name in METRIC_NAMES:
            samples[name].append(m[name])
    alpha = (1 - level) / 2
    return {
        name: [float(np.quantile(v, alpha)), float(np.quantile(v, 1 - alpha))]
        for name, v in samples.items()
    }
