"""Configurable custom CNN trained from scratch."""

from __future__ import annotations

import keras
from keras import layers, regularizers

from brain_tumor_detection.config import Config


def build_cnn(cfg: Config, name: str = "custom_cnn") -> keras.Model:
    """Build the custom CNN.

    Architecture: ``Rescaling(1/255)`` -> N x [Conv-BN-ReLU, Conv-BN-ReLU, MaxPool, SpatialDropout]
    -> GlobalAveragePooling -> Dense -> Dropout -> Dense(1, sigmoid).

    Design notes: two 3x3 convolutions per block give a good receptive field with few
    parameters; BatchNorm stabilises training on a tiny dataset; global average pooling
    (instead of Flatten) greatly reduces parameters, limits overfitting and keeps Grad-CAM
    well defined. He-normal initialisation suits ReLU. The input is raw 0-255 RGB.
    """
    size = cfg.preprocessing.image_size
    c = cfg.cnn
    reg = regularizers.l2(c.l2) if c.l2 else None
    init = "he_normal"

    inputs = keras.Input(shape=(size, size, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)
    for i, filters in enumerate(c.filters, start=1):
        for j in (1, 2):
            x = layers.Conv2D(
                filters,
                c.kernel_size,
                padding="same",
                use_bias=False,
                kernel_initializer=init,
                kernel_regularizer=reg,
                name=f"conv{i}_{j}",
            )(x)
            x = layers.BatchNormalization(name=f"bn{i}_{j}")(x)
            x = layers.Activation("relu", name=f"relu{i}_{j}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
        if c.spatial_dropout:
            x = layers.SpatialDropout2D(c.spatial_dropout, name=f"sdrop{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(
        c.dense_units,
        activation="relu",
        kernel_initializer=init,
        kernel_regularizer=reg,
        name="dense",
    )(x)
    x = layers.Dropout(c.dropout, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="tumor_probability")(x)
    return keras.Model(inputs, outputs, name=name)
