"""Test-set evaluation, model comparison tables and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from brain_tumor_detection.config import Config
from brain_tumor_detection.data.dataset import prepare_data
from brain_tumor_detection.evaluation.metrics import bootstrap_ci, compute_metrics
from brain_tumor_detection.evaluation.visualization import (
    plot_confusion_matrix,
    plot_metric_bars,
    plot_pr,
    plot_predictions,
    plot_roc,
)
from brain_tumor_detection.logger import get_logger
from brain_tumor_detection.models import load_model
from brain_tumor_detection.pipelines.inference import ModelRegistry
from brain_tumor_detection.pipelines.tracking import Tracker
from brain_tumor_detection.pipelines.training import predict_scores
from brain_tumor_detection.utils import read_json, write_json

logger = get_logger(__name__)

KEY_METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"]
# Column order of the Markdown table; must match its header row.
TABLE_METRICS = ["accuracy", "recall", "specificity", "precision", "f1", "roc_auc", "pr_auc"]


def select_best_model(validation_metrics: dict[str, dict[str, Any]]) -> str:
    """Pick a model using *validation* metrics only (never accuracy alone).

    Order: ROC-AUC, then sensitivity (missed tumors are the costlier error), then specificity.
    """

    def key(name: str) -> tuple[float, float, float]:
        m = validation_metrics[name]
        return (m.get("roc_auc") or 0.0, m.get("recall") or 0.0, m.get("specificity") or 0.0)

    return max(validation_metrics, key=key)


def _fmt(value: float | None, ci: list[float] | None = None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")


def evaluate_models(cfg: Config, names: list[str] | None = None, data_dir=None) -> dict[str, Any]:
    """Evaluate trained models on the held-out test split and write all reports.

    The decision threshold of each model was fixed on the validation split during training and
    is read from its metadata; nothing is tuned on the test split.
    """
    registry = ModelRegistry(cfg.path("models_dir"), cfg)
    names = names or registry.available()
    if not names:
        raise FileNotFoundError("No trained models found. Run scripts/train.py first.")
    splits, table, fingerprint = prepare_data(cfg, data_dir)
    X_test, y_test = splits["test"]
    # One image per duplicate group: duplicates in the test split would otherwise be counted
    # several times (a single missed slice can show up as multiple errors).
    test_groups = table.loc[table["split"] == "test", "group_id"].reset_index(drop=True)
    unique_mask = ~test_groups.duplicated().to_numpy()
    logger.info(
        "Evaluating on %d test images (%s); %d after collapsing duplicate groups",
        len(y_test),
        np.bincount(y_test).tolist(),
        int(unique_mask.sum()),
    )

    results: dict[str, Any] = {}
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    plots_dir, metrics_dir, reports_dir = (
        cfg.path(n) for n in ("plots_dir", "metrics_dir", "reports_dir")
    )
    for name in names:
        model_dir = cfg.path("models_dir") / name
        meta = read_json(model_dir / "metadata.json")
        if meta.get("dataset_fingerprint") != fingerprint:
            logger.warning("Model '%s' was trained on a different dataset fingerprint.", name)
        model = load_model(str(model_dir / "model.keras"))
        scores = predict_scores(model, X_test)
        threshold = float(meta["threshold"])
        metrics = compute_metrics(y_test, scores, threshold)
        cis = bootstrap_ci(
            y_test,
            scores,
            threshold,
            cfg.evaluation.bootstrap_samples,
            cfg.evaluation.confidence_level,
            cfg.project.seed,
        )
        results[name] = {
            "metrics": metrics,
            "metrics_unique_groups": compute_metrics(
                y_test[unique_mask], scores[unique_mask], threshold
            ),
            "confidence_intervals": cis,
            "confidence_level": cfg.evaluation.confidence_level,
            "bootstrap_samples": cfg.evaluation.bootstrap_samples,
            "validation_metrics": meta["validation_metrics"],
            "threshold_selected_on": meta.get("threshold_selected_on", "validation"),
            "model_version": meta["model_version"],
            "n_test": int(len(y_test)),
        }
        curves[name] = (y_test, scores)
        write_json(metrics_dir / f"{name}_test_metrics.json", results[name])
        plot_confusion_matrix(
            y_test,
            scores,
            threshold,
            cfg.data.class_names,
            plots_dir / f"{name}_confusion_matrix.png",
            title=f"{name} test",
        )
        plot_predictions(
            X_test,
            y_test,
            scores,
            threshold,
            cfg.data.class_names,
            plots_dir / f"{name}_test_predictions.png",
            title=f"{name}: test predictions",
        )
        plot_predictions(
            X_test,
            y_test,
            scores,
            threshold,
            cfg.data.class_names,
            plots_dir / f"{name}_test_errors.png",
            only_errors=True,
            title=f"{name}: misclassified test images",
        )
        logger.info(
            "%s test: acc=%.3f recall=%.3f spec=%.3f auc=%s FN=%d FP=%d",
            name,
            metrics["accuracy"],
            metrics["recall"],
            metrics["specificity"],
            _fmt(metrics["roc_auc"]),
            metrics["fn"],
            metrics["fp"],
        )

    plot_roc(curves, plots_dir / "roc_curves.png")
    plot_pr(curves, plots_dir / "precision_recall_curves.png")
    plot_metric_bars(
        {n: r["metrics"] for n, r in results.items()}, plots_dir / "model_comparison.png"
    )

    best = select_best_model({n: r["validation_metrics"] for n, r in results.items()})
    comparison = write_comparison(results, best, reports_dir)
    with Tracker(cfg, "evaluation") as tracker:
        tracker.log_params(
            {"models": ",".join(names), "n_test": len(y_test), "dataset_fingerprint": fingerprint}
        )
        for name, r in results.items():
            tracker.log_metrics(
                {
                    f"{name}_test_{k}": v
                    for k, v in r["metrics"].items()
                    if isinstance(v, int | float)
                }
            )
        tracker.log_artifacts(plots_dir, "plots")
        tracker.log_artifacts(reports_dir, "reports")
    return {"results": results, "recommended_by_validation": best, "comparison": comparison}


def write_comparison(results: dict[str, Any], best: str, reports_dir: Path) -> Path:
    """Write the model comparison table (CSV + Markdown)."""
    rows = []
    for name, r in results.items():
        m, ci = r["metrics"], r["confidence_intervals"]
        rows.append(
            {
                "model": name,
                "threshold": round(m["threshold"], 3),
                **{k: m[k] for k in KEY_METRICS},
                "tp": m["tp"],
                "fn": m["fn"],
                "fp": m["fp"],
                "tn": m["tn"],
                "fnr": m["false_negative_rate"],
                "fpr": m["false_positive_rate"],
                "val_roc_auc": r["validation_metrics"].get("roc_auc"),
            }
        )
    frame = pd.DataFrame(rows)
    reports_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(reports_dir / "model_comparison.csv", index=False)

    lines = ["# Model comparison (held-out test set)", ""]
    first = next(iter(results.values()))
    level = int(first["confidence_level"] * 100)
    lines += [
        f"Test images: {first['n_test']}. Intervals are {level}% stratified bootstrap CIs "
        f"({first['bootstrap_samples']} resamples). Thresholds were fixed on the validation "
        "split before the test set was scored.",
        "",
        "| Model | Accuracy | Sensitivity (recall) | Specificity | Precision | F1 | ROC-AUC "
        "| PR-AUC | FN | FP |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        m, ci = r["metrics"], r["confidence_intervals"]
        cells = [_fmt(m[k], ci.get(k)) for k in TABLE_METRICS]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {m['fn']} | {m['fp']} |")
    lines += [
        "",
        "Model preferred by **validation** metrics (ROC-AUC, then sensitivity, then "
        f"specificity): **{best}**.",
    ]
    if all("metrics_unique_groups" in r for r in results.values()):
        lines += [
            "",
            "## Test set with one image per duplicate group",
            "",
            "Duplicate and near-duplicate slices are kept together in one split, so a single "
            "difficult slice can appear several times in the test set. The table below keeps "
            "one image per group.",
            "",
            "| Model | Images | Accuracy | Sensitivity (recall) | Specificity | ROC-AUC "
            "| FN | FP |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, r in results.items():
            u = r["metrics_unique_groups"]
            lines.append(
                f"| {name} | {u['n']} | {_fmt(u['accuracy'])} | {_fmt(u['recall'])} | "
                f"{_fmt(u['specificity'])} | {_fmt(u['roc_auc'])} | {u['fn']} | {u['fp']} |"
            )
    lines += [
        "",
        "With a test set this small the intervals are wide; differences between models are "
        "often not statistically meaningful. False negatives (missed tumors) deserve the "
        "closest attention.",
    ]
    path = reports_dir / "model_comparison.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
