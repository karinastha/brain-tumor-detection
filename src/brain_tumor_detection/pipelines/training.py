"""Configuration-driven training for the custom CNN and VGG16 transfer learning."""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import keras
import numpy as np
import pandas as pd

from brain_tumor_detection import __version__
from brain_tumor_detection.config import Config
from brain_tumor_detection.data.dataset import compute_class_weights, make_dataset, prepare_data
from brain_tumor_detection.data.preprocessing import describe_preprocessing
from brain_tumor_detection.evaluation.metrics import compute_metrics, select_threshold
from brain_tumor_detection.evaluation.visualization import plot_history
from brain_tumor_detection.logger import get_logger
from brain_tumor_detection.models import build_model
from brain_tumor_detection.models.vgg16 import set_backbone_trainable
from brain_tumor_detection.pipelines.tracking import Tracker
from brain_tumor_detection.utils import detect_devices, set_global_seed, write_json

logger = get_logger(__name__)

MODEL_FILE = "model.keras"
METADATA_FILE = "metadata.json"


def predict_scores(model: keras.Model, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """Sigmoid scores (probability-like, uncalibrated) for raw 0-255 RGB images."""
    return np.asarray(model.predict(X.astype("float32"), batch_size=batch_size, verbose=0)).ravel()


def _monitor_mode(monitor: str) -> str:
    return "max" if any(k in monitor for k in ("acc", "auc", "recall", "precision")) else "min"


def compile_model(model: keras.Model, learning_rate: float, optimizer: str = "adam") -> None:
    """Compile for binary classification with metrics tracked on every epoch."""
    optimizers = {
        "adam": keras.optimizers.Adam,
        "rmsprop": keras.optimizers.RMSprop,
        "sgd": lambda learning_rate: keras.optimizers.SGD(learning_rate, momentum=0.9),
    }
    if optimizer not in optimizers:
        raise ValueError(f"Unknown optimizer '{optimizer}'. Choose from {sorted(optimizers)}")
    model.compile(
        optimizer=optimizers[optimizer](learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.Precision(name="precision"),
        ],
    )


class _EpochLogger(keras.callbacks.Callback):
    """Forward per-epoch metrics to the experiment tracker."""

    def __init__(self, tracker: Tracker, offset: int, prefix: str = "") -> None:
        super().__init__()
        self.tracker, self.offset, self.prefix = tracker, offset, prefix

    def on_epoch_end(self, epoch, logs=None):
        logs = dict(logs or {})
        logs["learning_rate"] = float(
            keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)
        )
        self.tracker.log_metrics(
            {f"{self.prefix}{k}": v for k, v in logs.items()}, step=self.offset + epoch
        )


def _callbacks(cfg: Config, weights_path: Path, tracker: Tracker, offset: int, prefix: str):
    t = cfg.training
    mode = _monitor_mode(t.monitor)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor=t.monitor,
            mode=mode,
            patience=t.early_stopping_patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            str(weights_path),
            monitor=t.monitor,
            mode=mode,
            save_best_only=True,
            save_weights_only=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor=t.monitor,
            mode=mode,
            factor=t.reduce_lr_factor,
            patience=t.reduce_lr_patience,
            min_lr=t.min_learning_rate,
        ),
        _EpochLogger(tracker, offset, prefix),
    ]


def _fit_stage(
    model, train_ds, val_ds, epochs, cfg, weights_path, tracker, offset, prefix, class_weight
):
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        shuffle=False,  # the tf.data pipeline already shuffles each epoch
        class_weight=class_weight,
        callbacks=_callbacks(cfg, weights_path, tracker, offset, prefix),
        verbose=2,
    )
    monitor = cfg.training.monitor
    values = history.history[monitor]
    best = max(values) if _monitor_mode(monitor) == "max" else min(values)
    return history.history, float(best)


def _save_inference_model(model: keras.Model, name: str, cfg: Config, path: Path) -> None:
    """Save weights in a fresh, un-compiled model so the file carries no optimizer state."""
    plain_cfg = replace(cfg, vgg16=replace(cfg.vgg16, weights=None))
    clean = build_model(name, plain_cfg)
    clean.set_weights(model.get_weights())
    clean.save(path)


def _smoke_subset(X, y, n: int, seed: int):
    """Small, class-balanced subset for fast end-to-end checks."""
    rng = np.random.default_rng(seed)
    idx = np.concatenate(
        [rng.permutation(np.flatnonzero(y == c))[: max(n // 2, 1)] for c in np.unique(y)]
    )
    return X[idx], y[idx]


def train_model(
    name: str,
    cfg: Config,
    *,
    smoke: bool = False,
    data_dir: str | Path | None = None,
    prepared: tuple | None = None,
    output_dir: str | Path | None = None,
    run_name: str | None = None,
    track: bool | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Train ``name`` (``cnn`` or ``vgg16``) and write the model artifact directory.

    Only the train and validation splits are used here; the test split is never touched.
    Returns the metadata dictionary that is also saved as ``metadata.json``.
    """
    t = cfg.training
    set_global_seed(cfg.project.seed)
    devices = detect_devices()
    logger.info(
        "Training '%s' on %s (TensorFlow %s)", name, devices["device"], devices["tensorflow"]
    )

    splits, table, fingerprint = prepared or prepare_data(cfg, data_dir)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    if smoke:
        X_train, y_train = _smoke_subset(X_train, y_train, t.smoke_samples, cfg.project.seed)
        X_val, y_val = _smoke_subset(X_val, y_val, t.smoke_samples // 2, cfg.project.seed)

    train_ds = make_dataset(X_train, y_train, t.batch_size, True, cfg)
    val_ds = make_dataset(X_val, y_val, t.batch_size, False, cfg)
    class_weight = compute_class_weights(y_train, cfg.num_classes) if t.use_class_weights else None

    out_dir = (
        Path(output_dir)
        if output_dir
        else cfg.path("models_dir") / (f"_smoke/{name}" if smoke else name)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(name, cfg)
    logger.info("Model '%s': %s parameters", model.name, f"{model.count_params():,}")
    model.summary(print_fn=lambda line: logger.info(line))

    stages: list[dict[str, Any]] = []
    history: dict[str, list[float]] = {}
    started = time.time()
    run_label = run_name or f"{name}{'-smoke' if smoke else ''}-{datetime.now():%Y%m%d-%H%M%S}"

    with Tracker(cfg, run_label, enabled=False if smoke else track) as tracker:
        tracker.log_params(
            {
                "model": name,
                "seed": cfg.project.seed,
                "training": cfg.to_dict()["training"],
                "preprocessing": describe_preprocessing(cfg),
                "augmentation": cfg.to_dict()["augmentation"],
                "architecture": cfg.to_dict()["cnn" if name == "cnn" else "vgg16"],
                "dataset_fingerprint": fingerprint,
                "n_train": len(y_train),
                "n_val": len(y_val),
                "parameters": model.count_params(),
            }
        )
        tracker.set_tags(
            {"device": devices["device"], "smoke": smoke, "package_version": __version__}
        )

        epochs1 = t.smoke_epochs if smoke else (t.stage1_epochs if name == "vgg16" else t.epochs)
        compile_model(model, t.learning_rate, t.optimizer)
        stage1_weights = out_dir / "stage1.weights.h5"
        h1, best1 = _fit_stage(
            model, train_ds, val_ds, epochs1, cfg, stage1_weights, tracker, 0, "", class_weight
        )
        history = {k: list(v) for k, v in h1.items()}
        stages.append(
            {
                "stage": "feature_extraction" if name == "vgg16" else "train",
                "epochs_run": len(h1["loss"]),
                "best_" + t.monitor: best1,
                "learning_rate": t.learning_rate,
                "trainable_backbone_layers": 0 if name == "vgg16" else None,
            }
        )
        final_stage = stages[-1]["stage"]

        if name == "vgg16" and not smoke and t.stage2_epochs > 0 and cfg.vgg16.finetune_layers > 0:
            unfrozen = set_backbone_trainable(model, cfg.vgg16.finetune_layers)
            compile_model(model, t.stage2_learning_rate, t.optimizer)
            stage2_weights = out_dir / "stage2.weights.h5"
            h2, best2 = _fit_stage(
                model,
                train_ds,
                val_ds,
                t.stage2_epochs,
                cfg,
                stage2_weights,
                tracker,
                len(h1["loss"]),
                "ft_",
                class_weight,
            )
            for key, values in h2.items():
                history.setdefault(key, []).extend(values)
            better = best2 < best1 if _monitor_mode(t.monitor) == "min" else best2 > best1
            stages.append(
                {
                    "stage": "fine_tuning",
                    "epochs_run": len(h2["loss"]),
                    "best_" + t.monitor: best2,
                    "learning_rate": t.stage2_learning_rate,
                    "trainable_backbone_layers": unfrozen,
                    "improved_over_stage1": bool(better),
                }
            )
            if better:
                final_stage = "fine_tuning"
            else:
                logger.info("Fine-tuning did not improve %s; keeping stage-1 weights.", t.monitor)
                model.load_weights(stage1_weights)
            stage2_weights.unlink(missing_ok=True)
        stage1_weights.unlink(missing_ok=True)
        duration = time.time() - started

        val_scores = predict_scores(model, X_val)
        threshold = select_threshold(y_val, val_scores, t.threshold_strategy, t.fixed_threshold)
        val_metrics = compute_metrics(y_val, val_scores, threshold)
        val_metrics_default = compute_metrics(y_val, val_scores, 0.5)

        _save_inference_model(model, name, cfg, out_dir / MODEL_FILE)
        history_df = pd.DataFrame({k: pd.Series(v) for k, v in history.items()})
        history_df.to_csv(out_dir / "history.csv", index_label="epoch")
        gradcam_layer = cfg.gradcam.cnn_layer if name == "cnn" else cfg.gradcam.vgg16_layer
        metadata = {
            "model_name": name,
            "model_version": f"{__version__}+{datetime.now(timezone.utc):%Y%m%d%H%M%S}",
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "smoke_test": smoke,
            "task": "binary_classification",
            "class_names": cfg.data.class_names,
            "label_map": {str(i): c for i, c in enumerate(cfg.data.class_names)},
            "positive_class": cfg.data.positive_class,
            "input": {
                "size": cfg.preprocessing.image_size,
                "channels": 3,
                "range": "raw RGB 0-255 (normalisation is inside the model)",
            },
            "preprocessing": describe_preprocessing(cfg),
            "threshold": threshold,
            "threshold_strategy": t.threshold_strategy,
            "threshold_selected_on": "validation",
            "gradcam_layer": gradcam_layer,
            "dataset_fingerprint": fingerprint,
            "split_sizes": {k: int(len(v[1])) for k, v in splits.items()},
            "seed": cfg.project.seed,
            "hyperparameters": cfg.to_dict()["training"],
            "architecture": cfg.to_dict()["cnn" if name == "cnn" else "vgg16"],
            "parameters": {
                "total": int(model.count_params()),
                "trainable": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
            },
            "stages": stages,
            "selected_stage": final_stage,
            "epochs_run": int(len(history["loss"])),
            "training_seconds": round(duration, 1),
            "validation_metrics": val_metrics,
            "validation_metrics_at_0.5": val_metrics_default,
            "devices": devices,
            "keras_version": keras.__version__,
            "disclaimer": "Research and educational use only; not a medical device.",
        }
        write_json(out_dir / METADATA_FILE, metadata)
        if save_plots and not smoke:
            plot_history(
                history, cfg.path("plots_dir") / f"{name}_training_history.png", title=name
            )
        tracker.log_metrics(
            {f"final_val_{k}": v for k, v in val_metrics.items() if isinstance(v, int | float)}
        )
        tracker.log_metrics({"training_seconds": duration})
        tracker.log_artifacts(out_dir, f"model_{name}")

    logger.info(
        "Saved %s | val AUC=%.3f recall=%.3f specificity=%.3f threshold=%.3f",
        out_dir,
        val_metrics["roc_auc"] or float("nan"),
        val_metrics["recall"],
        val_metrics["specificity"],
        threshold,
    )
    return metadata


def with_overrides(cfg: Config, **sections: dict[str, Any]) -> Config:
    """Copy ``cfg`` with ``{section: {key: value}}`` overrides (sections are dataclasses)."""
    updated = {name: replace(getattr(cfg, name), **values) for name, values in sections.items()}
    return replace(cfg, **updated)
