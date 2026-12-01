"""Plotting helpers (Agg backend; every function saves to disk when ``path`` is given)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402


def _finish(fig, path: str | Path | None):
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_history(history: dict[str, list[float]], path: str | Path | None = None, title: str = ""):
    """Accuracy and loss curves for training and validation."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss"), strict=True):
        if metric in history:
            ax.plot(history[metric], label="train")
        if f"val_{metric}" in history:
            ax.plot(history[f"val_{metric}"], label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel(label)
        ax.set_title(f"{title} {label}".strip())
        ax.legend()
        ax.grid(alpha=0.3)
    return _finish(fig, path)


def plot_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: str | Path | None = None):
    """ROC curves for several models: ``{name: (y_true, scores)}``."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("ROC curve (test set)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    return _finish(fig, path)


def plot_pr(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: str | Path | None = None):
    """Precision-recall curves for several models."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, (y, s) in curves.items():
        precision, recall, _ = precision_recall_curve(y, s)
        ax.plot(recall, precision, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.05)
    ax.set_title("Precision-recall curve (test set)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    return _finish(fig, path)


def plot_confusion_matrix(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    class_names: list[str],
    path: str | Path | None = None,
    title: str = "Confusion matrix",
):
    """Annotated confusion-matrix heatmap."""
    pred = (np.asarray(scores).ravel() >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=ax,
        xticklabels=class_names,
        yticklabels=class_names,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{title} (threshold={threshold:.2f})")
    return _finish(fig, path)


def plot_predictions(
    images: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    class_names: list[str],
    path: str | Path | None = None,
    only_errors: bool = False,
    max_images: int = 20,
    title: str = "",
):
    """Grid of predictions; wrong ones are titled in red (false negatives flagged ``FN``)."""
    pred = (np.asarray(scores).ravel() >= threshold).astype(int)
    idx = np.arange(len(y_true))
    if only_errors:
        idx = idx[pred != y_true]
    idx = idx[:max_images]
    if len(idx) == 0:
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.text(0.5, 0.5, "No images to show", ha="center", va="center")
        ax.axis("off")
        return _finish(fig, path)
    cols = min(5, len(idx))
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.7 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), idx, strict=False):
        ax.imshow(images[i].astype(np.uint8))
        wrong = pred[i] != y_true[i]
        kind = ""
        if wrong:
            kind = " (FN)" if y_true[i] == 1 else " (FP)"
        ax.set_title(
            f"true={class_names[y_true[i]]} pred={class_names[pred[i]]}\n"
            f"score={scores[i]:.2f}{kind}",
            fontsize=8,
            color="red" if wrong else "green",
        )
    if title:
        fig.suptitle(title)
    return _finish(fig, path)


def plot_metric_bars(table: dict[str, dict[str, Any]], path: str | Path | None = None):
    """Grouped bar chart comparing key metrics across models."""
    metrics = ["accuracy", "recall", "specificity", "precision", "f1", "roc_auc"]
    names = list(table)
    width = 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(9, 4))
    for k, name in enumerate(names):
        values = [table[name].get(m) or 0.0 for m in metrics]
        ax.bar(np.arange(len(metrics)) + k * width, values, width, label=name)
    ax.set_xticks(np.arange(len(metrics)) + width * (len(names) - 1) / 2)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_title("Test-set metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _finish(fig, path)
