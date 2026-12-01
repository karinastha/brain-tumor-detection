"""VGG16 transfer learning (feature extraction, then fine-tuning)."""

from __future__ import annotations

import keras
from keras import layers

from brain_tumor_detection.config import Config
from brain_tumor_detection.models.layers import VGG16Preprocess

BACKBONE_PREFIX = "block"


def build_vgg16(cfg: Config, name: str = "vgg16_transfer") -> keras.Model:
    """Build VGG16 with a custom head; the backbone is frozen (stage 1).

    The backbone layers are part of the top-level graph (not a nested model) so Grad-CAM can
    access ``block5_conv3`` directly. Raw 0-255 RGB input goes through the official VGG16
    preprocessing layer; no other normalisation is applied anywhere.
    """
    size = cfg.preprocessing.image_size
    v = cfg.vgg16
    inputs = keras.Input(shape=(size, size, 3), name="image")
    x = VGG16Preprocess(name="vgg16_preprocess")(inputs)
    backbone = keras.applications.VGG16(
        include_top=False, weights=v.weights, input_tensor=x, input_shape=(size, size, 3)
    )
    x = layers.GlobalAveragePooling2D(name="gap")(backbone.output)
    x = layers.Dense(v.dense_units, activation="relu", name="head_dense")(x)
    x = layers.Dropout(v.dropout, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="tumor_probability")(x)
    model = keras.Model(inputs, outputs, name=name)
    set_backbone_trainable(model, 0)
    return model


def backbone_layers(model: keras.Model) -> list[keras.layers.Layer]:
    """Ordered VGG16 backbone layers (those named ``block*``)."""
    return [layer for layer in model.layers if layer.name.startswith(BACKBONE_PREFIX)]


def set_backbone_trainable(model: keras.Model, n_last_layers: int) -> int:
    """Freeze the whole backbone, then unfreeze its last ``n_last_layers`` layers.

    BatchNorm is not present in VGG16, so no special handling is needed. Returns the number of
    unfrozen backbone layers. Re-compile the model after calling this.
    """
    layers_ = backbone_layers(model)
    for layer in layers_:
        layer.trainable = False
    if n_last_layers > 0:
        for layer in layers_[-n_last_layers:]:
            layer.trainable = True
    return sum(layer.trainable for layer in layers_)
