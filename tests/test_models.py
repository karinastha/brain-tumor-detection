from __future__ import annotations

import keras
import numpy as np
import pytest

from brain_tumor_detection.models import build_model, load_model
from brain_tumor_detection.models.layers import VGG16Preprocess
from brain_tumor_detection.models.vgg16 import backbone_layers, set_backbone_trainable

pytestmark = pytest.mark.slow


def test_cnn_shapes_and_output_range(cfg):
    model = build_model("cnn", cfg)
    assert model.input_shape == (None, 64, 64, 3)
    assert model.output_shape == (None, 1)
    out = model.predict(
        np.random.default_rng(0).uniform(0, 255, (3, 64, 64, 3)).astype("float32"), verbose=0
    )
    assert out.shape == (3, 1) and ((out >= 0) & (out <= 1)).all()


def test_vgg16_structure_and_freezing(cfg):
    model = build_model("vgg16", cfg)
    assert model.output_shape == (None, 1)
    assert all(not layer.trainable for layer in backbone_layers(model))
    assert any(layer.name == "block5_conv3" for layer in model.layers)
    assert set_backbone_trainable(model, cfg.vgg16.finetune_layers) == cfg.vgg16.finetune_layers
    trainable = [layer.name for layer in backbone_layers(model) if layer.trainable]
    assert trainable[-1] == "block5_pool" and len(trainable) == cfg.vgg16.finetune_layers


def test_vgg_preprocess_layer_matches_keras_reference():
    x = np.random.default_rng(0).uniform(0, 255, (2, 32, 32, 3)).astype("float32")
    expected = keras.applications.vgg16.preprocess_input(x.copy())
    np.testing.assert_allclose(VGG16Preprocess()(x).numpy(), expected, atol=1e-4)


def test_model_roundtrip_through_keras_file(cfg, tmp_path):
    for name in ("cnn", "vgg16"):
        model = build_model(name, cfg)
        path = tmp_path / f"{name}.keras"
        model.save(path)
        reloaded = load_model(str(path))
        x = np.random.default_rng(1).uniform(0, 255, (2, 64, 64, 3)).astype("float32")
        np.testing.assert_allclose(
            model.predict(x, verbose=0), reloaded.predict(x, verbose=0), atol=1e-5
        )


def test_unknown_model_name(cfg):
    with pytest.raises(ValueError):
        build_model("resnet", cfg)
