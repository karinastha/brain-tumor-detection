"""Model factory."""

from __future__ import annotations

import keras

from brain_tumor_detection.config import Config
from brain_tumor_detection.models.cnn import build_cnn
from brain_tumor_detection.models.layers import VGG16Preprocess
from brain_tumor_detection.models.vgg16 import build_vgg16

MODEL_NAMES = ("cnn", "vgg16")


def build_model(name: str, cfg: Config) -> keras.Model:
    """Build a model by short name (``cnn`` or ``vgg16``)."""
    if name == "cnn":
        return build_cnn(cfg)
    if name == "vgg16":
        return build_vgg16(cfg)
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}.")


def load_model(path: str):
    """Load a saved ``.keras`` model (custom layers are registered on import)."""
    return keras.models.load_model(
        path, compile=False, custom_objects={"VGG16Preprocess": VGG16Preprocess}
    )


__all__ = ["MODEL_NAMES", "build_model", "load_model"]
