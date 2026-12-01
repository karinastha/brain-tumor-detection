"""Custom Keras layers that make models self-contained (normalisation lives in the model)."""

from __future__ import annotations

import keras
from keras import ops

# Per-channel ImageNet means in BGR order, as used by the original VGG16 weights.
_VGG_MEAN_BGR = (103.939, 116.779, 123.68)


@keras.saving.register_keras_serializable(package="btd")
class VGG16Preprocess(keras.layers.Layer):
    """Official VGG16 ("caffe" mode) preprocessing: RGB -> BGR, subtract ImageNet mean.

    Equivalent to ``keras.applications.vgg16.preprocess_input`` for inputs in 0-255 RGB,
    implemented as a layer so that the saved model needs no external preprocessing step.
    """

    def call(self, inputs):
        bgr = ops.flip(inputs, axis=-1)
        mean = ops.convert_to_tensor(_VGG_MEAN_BGR, dtype=bgr.dtype)
        return bgr - mean

    def compute_output_shape(self, input_shape):
        return input_shape
