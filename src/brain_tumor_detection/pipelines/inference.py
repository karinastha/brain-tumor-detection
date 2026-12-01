"""Reusable inference pipeline and model registry."""

from __future__ import annotations

import base64
import io
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from brain_tumor_detection.config import Config, PreprocessingConfig, load_config
from brain_tumor_detection.data.preprocessing import (
    ImageSource,
    InvalidImageError,
    preprocess_image,
)
from brain_tumor_detection.explainability.gradcam import NOTE as GRADCAM_NOTE
from brain_tumor_detection.explainability.gradcam import GradCAM, overlay_heatmap
from brain_tumor_detection.logger import get_logger
from brain_tumor_detection.utils import read_json

logger = get_logger(__name__)

MODEL_FILE = "model.keras"
METADATA_FILE = "metadata.json"
SCORE_NOTE = (
    "Scores come from an uncalibrated sigmoid output and must not be read as clinical "
    "probabilities. For research and educational use only."
)


class ModelNotFoundError(FileNotFoundError):
    """Raised when a requested model artifact is missing or incomplete."""


def png_base64(array: np.ndarray) -> str:
    """Encode an RGB ``uint8`` array as a base64 PNG string."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@dataclass
class Prediction:
    """Result of one inference call."""

    label: int
    predicted_class: str
    tumor_detected: bool
    score: float
    threshold: float
    model_name: str
    model_version: str
    preprocessed: np.ndarray = field(repr=False, default=None)
    heatmap: np.ndarray | None = field(repr=False, default=None)
    overlay: np.ndarray | None = field(repr=False, default=None)
    gradcam_layer: str | None = None

    def to_dict(self, include_images: bool = True) -> dict[str, Any]:
        """JSON-serialisable representation (images as base64 PNG)."""
        out: dict[str, Any] = {
            "predicted_class": self.predicted_class,
            "tumor_detected": self.tumor_detected,
            "score": round(self.score, 6),
            "threshold": round(self.threshold, 6),
            "model": {"name": self.model_name, "version": self.model_version},
            "score_note": SCORE_NOTE,
        }
        if self.overlay is not None:
            explain: dict[str, Any] = {
                "method": "grad-cam",
                "layer": self.gradcam_layer,
                "note": GRADCAM_NOTE,
            }
            if include_images:
                explain["overlay_png_base64"] = png_base64(self.overlay)
                explain["input_png_base64"] = png_base64(self.preprocessed)
            out["explainability"] = explain
        return out


class Predictor:
    """Loads one trained model once and serves predictions (thread-safe)."""

    def __init__(self, model_dir: str | Path, cfg: Config | None = None) -> None:
        import keras

        from brain_tumor_detection.models import load_model

        self.model_dir = Path(model_dir)
        model_path, meta_path = self.model_dir / MODEL_FILE, self.model_dir / METADATA_FILE
        if not model_path.is_file() or not meta_path.is_file():
            raise ModelNotFoundError(
                f"Incomplete model artifact in {self.model_dir} "
                f"(expected {MODEL_FILE} and {METADATA_FILE}). Train the model first."
            )
        self.metadata: dict[str, Any] = read_json(meta_path)
        self.cfg = cfg or load_config()
        self.model: keras.Model = load_model(str(model_path))
        self.class_names: list[str] = self.metadata["class_names"]
        self.threshold: float = float(self.metadata["threshold"])
        self.preprocessing = PreprocessingConfig(**_preproc_kwargs(self.metadata["preprocessing"]))
        self._lock = threading.Lock()
        self._explainer: GradCAM | None = None
        # Warm up so the first request is not slow.
        size = self.preprocessing.image_size
        self.model(np.zeros((1, size, size, 3), dtype="float32"), training=False)

    @property
    def name(self) -> str:
        return self.metadata["model_name"]

    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    def preprocess(self, image: ImageSource) -> np.ndarray:
        """Validate and preprocess an input exactly like the training pipeline."""
        return preprocess_image(image, self.preprocessing, self.cfg.data.min_image_side)

    def predict(
        self,
        image: ImageSource,
        threshold: float | None = None,
        explain: bool = False,
    ) -> Prediction:
        """Classify one MRI image. Raises :class:`InvalidImageError` for unusable input."""
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        pre = self.preprocess(image)
        thr = self.threshold if threshold is None else float(threshold)
        with self._lock:
            score = float(
                np.asarray(self.model(pre[None].astype("float32"), training=False)).ravel()[0]
            )
            heatmap = overlay = layer = None
            if explain:
                if self._explainer is None:
                    configured = self.metadata.get("gradcam_layer")
                    self._explainer = GradCAM(self.model, configured)
                layer = self._explainer.layer_name
                heatmap = self._explainer.heatmap(pre[None].astype("float32"), 1)
                overlay = overlay_heatmap(pre, heatmap, self.cfg.gradcam.alpha)
        label = int(score >= thr)
        return Prediction(
            label=label,
            predicted_class=self.class_names[label],
            tumor_detected=self.class_names[label] == self.cfg.data.positive_class,
            score=score,
            threshold=thr,
            model_name=self.name,
            model_version=self.version,
            preprocessed=pre,
            heatmap=heatmap,
            overlay=overlay,
            gradcam_layer=layer,
        )


def _preproc_kwargs(raw: dict[str, Any]) -> dict[str, Any]:
    from brain_tumor_detection.config import CropConfig

    kwargs = dict(raw)
    kwargs["crop"] = CropConfig(**raw.get("crop", {}))
    return kwargs


class ModelRegistry:
    """Discovers model artifacts under ``models_dir`` and lazily loads each at most once."""

    def __init__(self, models_dir: str | Path, cfg: Config | None = None) -> None:
        self.models_dir = Path(models_dir)
        self.cfg = cfg
        self._loaded: dict[str, Predictor] = {}
        self._lock = threading.Lock()

    def available(self) -> list[str]:
        """Names of complete model artifacts (folders starting with ``_`` are ignored)."""
        if not self.models_dir.is_dir():
            return []
        return sorted(
            d.name
            for d in self.models_dir.iterdir()
            if d.is_dir()
            and not d.name.startswith("_")
            and (d / MODEL_FILE).is_file()
            and (d / METADATA_FILE).is_file()
        )

    def describe(self, name: str) -> dict[str, Any]:
        """Metadata of one model without loading weights."""
        if name not in self.available():
            raise ModelNotFoundError(f"Model '{name}' not found in {self.models_dir}")
        meta = read_json(self.models_dir / name / METADATA_FILE)
        return {
            "name": meta["model_name"],
            "version": meta["model_version"],
            "threshold": meta["threshold"],
            "threshold_strategy": meta.get("threshold_strategy"),
            "class_names": meta["class_names"],
            "input_size": meta["input"]["size"],
            "parameters": meta.get("parameters"),
            "validation_metrics": {
                k: meta.get("validation_metrics", {}).get(k)
                for k in ("accuracy", "recall", "specificity", "precision", "f1", "roc_auc")
            },
            "created_at_utc": meta.get("created_at_utc"),
            "dataset_fingerprint": meta.get("dataset_fingerprint"),
        }

    def get(self, name: str) -> Predictor:
        """Return the (cached) predictor for ``name``."""
        if name not in self.available():
            raise ModelNotFoundError(f"Model '{name}' not found in {self.models_dir}")
        with self._lock:
            if name not in self._loaded:
                logger.info("Loading model '%s'", name)
                self._loaded[name] = Predictor(self.models_dir / name, self.cfg)
            return self._loaded[name]


__all__ = [
    "InvalidImageError",
    "ModelNotFoundError",
    "ModelRegistry",
    "Prediction",
    "Predictor",
]
