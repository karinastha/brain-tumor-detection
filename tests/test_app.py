from __future__ import annotations

import io

import numpy as np
import pytest
from helpers import synthetic_image
from PIL import Image

from app import create_app

pytestmark = pytest.mark.slow


def _png(size: int = 96) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(synthetic_image(1, np.random.default_rng(2), size=size)).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture()
def client(trained_models):
    cfg, models_dir = trained_models
    app = create_app(
        {"BTD_MODELS_DIR": str(models_dir), "BTD_DEFAULT_MODEL": "cnn", "TESTING": True}, cfg=cfg
    )
    return app.test_client()


@pytest.fixture()
def empty_client(tmp_path, trained_models):
    cfg, _ = trained_models
    app = create_app({"BTD_MODELS_DIR": str(tmp_path / "none"), "TESTING": True}, cfg=cfg)
    return app.test_client()


def _post(client, data: bytes, filename: str = "scan.png", **fields):
    return client.post(
        "/api/predict",
        data={"file": (io.BytesIO(data), filename), **fields},
        content_type="multipart/form-data",
    )


def test_pages_render(client):
    home = client.get("/")
    assert home.status_code == 200
    assert (
        b"research and educational" in home.data.lower() or b"Research &amp; education" in home.data
    )
    models = client.get("/models")
    assert models.status_code == 200 and b"cnn" in models.data


def test_health_and_models_api(client):
    assert client.get("/health").get_json() == {"status": "ok", "models_available": ["cnn"]}
    models = client.get("/api/models").get_json()["models"]
    assert models[0]["name"] == "cnn" and "validation_metrics" in models[0]


def test_predict_success(client):
    response = _post(client, _png(), model="cnn")
    assert response.status_code == 200
    body = response.get_json()
    assert set(body) >= {
        "predicted_class",
        "tumor_detected",
        "score",
        "threshold",
        "model",
        "score_note",
    }
    assert body["model"]["name"] == "cnn" and "explainability" not in body


def test_predict_with_gradcam_and_threshold(client):
    body = _post(client, _png(), explain="true", threshold="0.0").get_json()
    assert body["predicted_class"] == "yes" and body["threshold"] == 0.0
    assert body["explainability"]["overlay_png_base64"]


@pytest.mark.parametrize(
    ("data", "filename", "fields", "status"),
    [
        (b"not an image", "scan.png", {}, 422),
        (b"<script>alert(1)</script>", "scan.png", {}, 422),
        (b"GIF89a....", "scan.gif", {}, 422),
        (None, "scan.png", {"model": "nope"}, 404),
        (None, "scan.png", {"threshold": "abc"}, 400),
        (None, "scan.png", {"threshold": "2"}, 400),
    ],
)
def test_predict_rejects_invalid_requests(client, data, filename, fields, status):
    response = _post(client, data if data is not None else _png(), filename, **fields)
    assert response.status_code == status
    assert response.get_json()["error"]


def test_predict_without_file(client):
    assert client.post("/api/predict", data={}).status_code == 400


def test_predict_rejects_oversized_upload(trained_models):
    cfg, models_dir = trained_models
    app = create_app(
        {"BTD_MODELS_DIR": str(models_dir), "BTD_MAX_UPLOAD_MB": 1, "TESTING": True}, cfg=cfg
    )
    response = _post(app.test_client(), b"0" * (2 * 1024 * 1024))
    assert response.status_code == 413


def test_missing_model_artifacts_return_503(empty_client):
    assert empty_client.get("/health").get_json()["models_available"] == []
    response = _post(empty_client, _png())
    assert response.status_code == 503
    assert empty_client.get("/").status_code == 200


def test_unknown_route_is_json_for_api_and_html_otherwise(client):
    assert client.get("/api/nothing").get_json()["error"] == "Not Found"
    assert client.get("/nothing").status_code == 404


def test_uploads_are_not_written_to_disk(client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _post(client, _png())
    assert list(tmp_path.iterdir()) == []
