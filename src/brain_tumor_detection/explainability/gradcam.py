"""Grad-CAM for the custom CNN and VGG16 (Keras 3 / TensorFlow backend)."""

from __future__ import annotations

import cv2
import keras
import numpy as np
import tensorflow as tf

from brain_tumor_detection.logger import get_logger

logger = get_logger(__name__)

NOTE = (
    "Grad-CAM highlights image regions that influenced the model's score. It does not "
    "delineate tumor boundaries and has no clinically validated localisation accuracy."
)


def find_last_conv_layer(model: keras.Model) -> str:
    """Name of the last 2-D convolution layer in ``model``."""
    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Conv2D):
            return layer.name
    raise ValueError("Model has no Conv2D layer; Grad-CAM is not applicable.")


class GradCAM:
    """Gradient-weighted class activation maps for a single-output sigmoid classifier."""

    def __init__(self, model: keras.Model, layer_name: str | None = None) -> None:
        names = {layer.name for layer in model.layers}
        if layer_name and layer_name not in names:
            logger.warning("Grad-CAM layer '%s' not found; selecting automatically.", layer_name)
            layer_name = None
        self.layer_name = layer_name or find_last_conv_layer(model)
        self.model = model
        self._grad_model = keras.Model(
            model.inputs, [model.get_layer(self.layer_name).output, model.output]
        )

    def heatmap(self, batch: np.ndarray, target_class: int = 1) -> np.ndarray:
        """Heatmap in [0, 1] with the spatial size of the chosen convolutional layer.

        Args:
            batch: float array of shape (1, H, W, 3) in raw 0-255 RGB.
            target_class: 1 explains evidence for the positive class (tumor); 0 explains
                evidence for the negative class.
        """
        x = tf.convert_to_tensor(batch, dtype=tf.float32)
        with tf.GradientTape() as tape:
            conv_out, preds = self._grad_model(x, training=False)
            score = preds[:, 0] if target_class == 1 else 1.0 - preds[:, 0]
        grads = tape.gradient(score, conv_out)
        if grads is None:
            raise RuntimeError("Gradients could not be computed for the selected layer.")
        weights = tf.reduce_mean(grads, axis=(1, 2))  # (B, C)
        cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
        cam = tf.nn.relu(cam).numpy()
        peak = cam.max()
        return cam / peak if peak > 0 else np.zeros_like(cam)


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a JET-coloured heatmap onto an RGB ``uint8`` image."""
    height, width = image.shape[:2]
    resized = cv2.resize(heatmap.astype("float32"), (width, height), interpolation=cv2.INTER_CUBIC)
    colored = cv2.applyColorMap(np.uint8(255 * np.clip(resized, 0, 1)), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    blended = (1 - alpha) * image.astype("float32") + alpha * colored.astype("float32")
    return np.clip(blended, 0, 255).astype("uint8")


def explain_image(
    model: keras.Model,
    image: np.ndarray,
    layer_name: str | None = None,
    alpha: float = 0.4,
    target_class: int = 1,
    explainer: GradCAM | None = None,
) -> dict:
    """Grad-CAM for one preprocessed ``uint8`` RGB image.

    Returns ``{"heatmap", "overlay", "layer"}``. Raises ``ValueError`` for invalid input.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("image must be an array of shape (H, W, 3)")
    explainer = explainer or GradCAM(model, layer_name)
    heat = explainer.heatmap(image[None].astype("float32"), target_class)
    return {
        "heatmap": heat,
        "overlay": overlay_heatmap(image, heat, alpha),
        "layer": explainer.layer_name,
    }
