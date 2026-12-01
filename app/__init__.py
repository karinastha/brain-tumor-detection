"""Flask application factory for brain tumor MRI classification (research/education only)."""

from __future__ import annotations

import logging
import os
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from brain_tumor_detection.config import Config, load_config
from brain_tumor_detection.logger import configure_logging
from brain_tumor_detection.pipelines.inference import ModelRegistry

DISCLAIMER = (
    "This tool is for research and educational purposes only. It is not a medical device, "
    "has not been clinically validated and is not a substitute for a qualified medical "
    "professional. Do not use it to make health decisions."
)


def create_app(overrides: dict[str, Any] | None = None, cfg: Config | None = None) -> Flask:
    """Create the Flask app.

    Environment variables (all optional): ``BTD_MODELS_DIR``, ``BTD_MAX_UPLOAD_MB``,
    ``BTD_LOG_LEVEL``, ``BTD_DEFAULT_MODEL``. ``overrides`` (used by tests) wins over both.
    """
    cfg = cfg or load_config()
    configure_logging(os.environ.get("BTD_LOG_LEVEL", "INFO"))

    app = Flask(__name__)
    app.config.update(
        BTD_MODELS_DIR=os.environ.get("BTD_MODELS_DIR", str(cfg.path("models_dir"))),
        BTD_MAX_UPLOAD_MB=int(os.environ.get("BTD_MAX_UPLOAD_MB", cfg.app.max_upload_mb)),
        BTD_DEFAULT_MODEL=os.environ.get("BTD_DEFAULT_MODEL", "vgg16"),
        BTD_ALLOWED_EXTENSIONS=tuple(e.lower() for e in cfg.app.allowed_extensions),
        BTD_MAX_IMAGE_SIDE=cfg.app.max_image_side,
    )
    app.config.update(overrides or {})
    app.config["MAX_CONTENT_LENGTH"] = app.config["BTD_MAX_UPLOAD_MB"] * 1024 * 1024
    app.config["BTD_CFG"] = cfg
    app.extensions["btd_registry"] = ModelRegistry(app.config["BTD_MODELS_DIR"], cfg)

    from app.routes import bp

    app.register_blueprint(bp)

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {"disclaimer": DISCLAIMER}

    @app.errorhandler(HTTPException)
    def handle_http_error(exc: HTTPException):
        message = exc.description or exc.name
        if exc.code == 413:
            message = f"File too large (limit {app.config['BTD_MAX_UPLOAD_MB']} MB)."
        if request.path.startswith("/api/"):
            return jsonify({"error": exc.name, "message": message}), exc.code
        return render_template("error.html", code=exc.code, message=message), exc.code

    @app.errorhandler(Exception)
    def handle_unexpected(exc: Exception):
        logging.getLogger(__name__).exception("Unhandled error")
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal Server Error", "message": "Unexpected error."}), 500
        return render_template("error.html", code=500, message="Unexpected error."), 500

    return app
