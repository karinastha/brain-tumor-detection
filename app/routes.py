"""HTTP routes: pages, health check and JSON prediction API."""

from __future__ import annotations

import io
from pathlib import Path

from flask import Blueprint, current_app, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from brain_tumor_detection.data.preprocessing import InvalidImageError
from brain_tumor_detection.logger import get_logger
from brain_tumor_detection.pipelines.inference import ModelNotFoundError, ModelRegistry

logger = get_logger(__name__)
bp = Blueprint("main", __name__)

ALLOWED_FORMATS = {"JPEG", "PNG"}
TRUE_VALUES = {"1", "true", "yes", "on"}


def _registry() -> ModelRegistry:
    return current_app.extensions["btd_registry"]


def _error(status: int, error: str, message: str):
    return jsonify({"error": error, "message": message}), status


@bp.get("/")
def index():
    models = _registry().available()
    default = current_app.config["BTD_DEFAULT_MODEL"]
    return render_template(
        "index.html",
        models=models,
        default_model=default if default in models else (models[0] if models else None),
        max_mb=current_app.config["BTD_MAX_UPLOAD_MB"],
        extensions=", ".join(current_app.config["BTD_ALLOWED_EXTENSIONS"]),
    )


@bp.get("/models")
def models_page():
    registry = _registry()
    return render_template(
        "models.html", models=[registry.describe(n) for n in registry.available()]
    )


@bp.get("/health")
def health():
    return jsonify({"status": "ok", "models_available": _registry().available()})


@bp.get("/api/models")
def api_models():
    registry = _registry()
    return jsonify({"models": [registry.describe(n) for n in registry.available()]})


def _validate_upload(data: bytes, filename: str) -> None:
    """Raise ``InvalidImageError`` unless the bytes are a reasonably sized JPEG/PNG image."""
    suffix = Path(filename).suffix.lower()
    allowed = current_app.config["BTD_ALLOWED_EXTENSIONS"]
    if suffix not in allowed:
        raise InvalidImageError(f"Unsupported file type '{suffix}'. Allowed: {', '.join(allowed)}")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt, (width, height) = probe.format, probe.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("The file is not a valid image.") from exc
    if fmt not in ALLOWED_FORMATS:
        raise InvalidImageError(f"Unsupported image format '{fmt}'. Use JPEG or PNG.")
    limit = current_app.config["BTD_MAX_IMAGE_SIDE"]
    if max(width, height) > limit:
        raise InvalidImageError(
            f"Image is too large ({width}x{height}); maximum side is {limit}px."
        )


@bp.post("/api/predict")
def api_predict():
    """Classify an uploaded MRI image. Uploads are processed in memory and never stored."""
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return _error(
            400, "Bad Request", "Missing file: send multipart/form-data with a 'file' field."
        )
    registry = _registry()
    available = registry.available()
    name = request.form.get("model") or current_app.config["BTD_DEFAULT_MODEL"]
    if not available:
        return _error(
            503, "Service Unavailable", "No trained models are available. Train a model first."
        )
    if name not in available:
        return _error(
            404, "Not Found", f"Unknown model '{name}'. Available: {', '.join(available)}"
        )

    threshold = None
    raw_threshold = request.form.get("threshold")
    if raw_threshold not in (None, ""):
        try:
            threshold = float(raw_threshold)
        except ValueError:
            return _error(400, "Bad Request", "threshold must be a number between 0 and 1.")
        if not 0.0 <= threshold <= 1.0:
            return _error(400, "Bad Request", "threshold must be between 0 and 1.")
    explain = request.form.get("explain", "false").lower() in TRUE_VALUES

    data = upload.read()
    safe_name = secure_filename(upload.filename) or "upload"
    try:
        _validate_upload(data, safe_name)
        result = registry.get(name).predict(data, threshold=threshold, explain=explain)
    except InvalidImageError as exc:
        return _error(422, "Unprocessable Entity", str(exc))
    except ModelNotFoundError as exc:
        return _error(503, "Service Unavailable", str(exc))
    finally:
        del data

    logger.info("Prediction served: model=%s class=%s", name, result.predicted_class)
    return jsonify(result.to_dict(include_images=explain))
