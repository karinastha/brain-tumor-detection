from __future__ import annotations

import io

import numpy as np
import pytest
from helpers import synthetic_image
from PIL import Image

from brain_tumor_detection.explainability.gradcam import (
    GradCAM,
    explain_image,
    find_last_conv_layer,
)
from brain_tumor_detection.pipelines.inference import (
    InvalidImageError,
    ModelNotFoundError,
    ModelRegistry,
    Predictor,
)
from brain_tumor_detection.utils import read_json

pytestmark = pytest.mark.slow


def _png(label: int = 1, size: int = 96) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(synthetic_image(label, np.random.default_rng(label), size=size)).save(
        buffer, "PNG"
    )
    return buffer.getvalue()


def test_training_writes_complete_artifact(trained_models):
    cfg, models_dir = trained_models
    meta = read_json(models_dir / "cnn" / "metadata.json")
    assert (models_dir / "cnn" / "model.keras").is_file()
    assert meta["class_names"] == ["no", "yes"]
    assert meta["threshold_selected_on"] == "validation"
    assert meta["preprocessing"]["image_size"] == 64
    assert meta["epochs_run"] >= 1 and 0.0 <= meta["threshold"] <= 1.0
    assert meta["split_sizes"]["test"] == 6
    assert (cfg.path("plots_dir") / "cnn_training_history.png").is_file()


def test_predictor_returns_structured_result(trained_models):
    cfg, models_dir = trained_models
    predictor = Predictor(models_dir / "cnn", cfg)
    result = predictor.predict(_png())
    data = result.to_dict()
    assert data["predicted_class"] in {"no", "yes"}
    assert 0.0 <= data["score"] <= 1.0
    assert data["model"]["name"] == "cnn" and "explainability" not in data
    forced = predictor.predict(_png(), threshold=0.0)
    assert forced.predicted_class == "yes" and forced.tumor_detected
    assert predictor.predict(_png(), threshold=1.0).threshold == 1.0


def test_predictor_rejects_bad_input(trained_models):
    cfg, models_dir = trained_models
    predictor = Predictor(models_dir / "cnn", cfg)
    with pytest.raises(InvalidImageError):
        predictor.predict(b"garbage")
    with pytest.raises(ValueError):
        predictor.predict(_png(), threshold=1.5)


def test_predictor_gradcam_output(trained_models):
    cfg, models_dir = trained_models
    result = Predictor(models_dir / "cnn", cfg).predict(_png(), explain=True)
    assert result.overlay.shape == (64, 64, 3) and result.overlay.dtype == np.uint8
    assert result.heatmap.min() >= 0 and result.heatmap.max() <= 1
    payload = result.to_dict()["explainability"]
    assert payload["method"] == "grad-cam" and payload["overlay_png_base64"]
    assert "not" in payload["note"]


def test_gradcam_layer_selection(trained_models):
    from brain_tumor_detection.models import load_model

    _, models_dir = trained_models
    model = load_model(str(models_dir / "cnn" / "model.keras"))
    assert find_last_conv_layer(model) == "conv2_2"
    assert GradCAM(model, "does_not_exist").layer_name == "conv2_2"
    image = synthetic_image(1, np.random.default_rng(0), size=64)
    out = explain_image(model, image, "conv1_1")
    assert out["layer"] == "conv1_1"
    with pytest.raises(ValueError):
        explain_image(model, image[..., 0])


def test_vgg16_gradcam_uses_block5_conv3(cfg):
    from brain_tumor_detection.models import build_model

    model = build_model("vgg16", cfg)
    out = explain_image(
        model, synthetic_image(1, np.random.default_rng(0), size=64), "block5_conv3"
    )
    assert out["layer"] == "block5_conv3" and out["overlay"].shape == (64, 64, 3)
    assert GradCAM(model).layer_name == "block5_conv3"


def test_registry_discovery_and_missing_artifacts(trained_models, tmp_path):
    cfg, models_dir = trained_models
    registry = ModelRegistry(models_dir, cfg)
    assert registry.available() == ["cnn"]
    assert registry.get("cnn") is registry.get("cnn")
    assert registry.describe("cnn")["input_size"] == 64
    with pytest.raises(ModelNotFoundError):
        registry.get("vgg16")
    assert ModelRegistry(tmp_path / "empty", cfg).available() == []
    incomplete = tmp_path / "models" / "cnn"
    incomplete.mkdir(parents=True)
    (incomplete / "metadata.json").write_text("{}")
    with pytest.raises(ModelNotFoundError):
        Predictor(incomplete, cfg)


def test_smoke_training_is_isolated_from_real_artifacts(cfg):
    import pandas as pd
    from helpers import make_arrays

    from brain_tumor_detection.pipelines.training import train_model

    X, y = make_arrays(16, 64)
    table = pd.DataFrame({"label": y, "split": ["train"] * 20 + ["val"] * 12})
    splits = {"train": (X[:20], y[:20]), "val": (X[20:], y[20:])}
    meta = train_model("cnn", cfg, smoke=True, prepared=(splits, table, "synthetic"))
    assert meta["smoke_test"] is True
    assert (cfg.path("models_dir") / "_smoke" / "cnn" / "model.keras").is_file()
    assert ModelRegistry(cfg.path("models_dir"), cfg).available() == []
