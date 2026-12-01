from __future__ import annotations

import io

import numpy as np
import pytest
from helpers import synthetic_image
from PIL import Image

from brain_tumor_detection.config import CropConfig, PreprocessingConfig
from brain_tumor_detection.data.preprocessing import (
    InvalidImageError,
    crop_brain,
    load_image,
    pad_to_square,
    preprocess_array,
    preprocess_image,
)


def _png_bytes(array: np.ndarray, mode: str | None = None) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode).save(buffer, format="PNG")
    return buffer.getvalue()


def test_load_image_converts_modes_to_rgb():
    gray = np.full((64, 64), 120, np.uint8)
    rgba = np.dstack([np.full((64, 64, 3), 200, np.uint8), np.full((64, 64), 255, np.uint8)])
    assert load_image(_png_bytes(gray)).shape == (64, 64, 3)
    assert load_image(_png_bytes(rgba)).shape == (64, 64, 3)
    sixteen = (np.arange(64 * 64).reshape(64, 64) % 65535).astype(np.uint16)
    out = load_image(Image.fromarray(sixteen))
    assert out.dtype == np.uint8 and out.max() <= 255


@pytest.mark.parametrize("payload", [b"", b"not an image", b"\x89PNG\r\n\x1a\ntruncated"])
def test_load_image_rejects_garbage(payload):
    with pytest.raises(InvalidImageError):
        load_image(payload)


def test_load_image_rejects_tiny_and_missing(tmp_path):
    with pytest.raises(InvalidImageError):
        load_image(np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(InvalidImageError):
        load_image(tmp_path / "missing.png")


def test_crop_removes_black_border():
    img = synthetic_image(0, np.random.default_rng(0), size=128, pad=30)
    cropped, applied = crop_brain(img, CropConfig())
    assert applied
    assert cropped.shape[0] < img.shape[0] and cropped.shape[1] < img.shape[1]


def test_crop_falls_back_when_nothing_found():
    blank = np.zeros((100, 100, 3), np.uint8)
    out, applied = crop_brain(blank, CropConfig())
    assert not applied and out.shape == blank.shape


def test_crop_falls_back_when_region_too_small():
    img = np.zeros((200, 200, 3), np.uint8)
    img[95:105, 95:105] = 255
    _, applied = crop_brain(img, CropConfig(min_area_ratio=0.2))
    assert not applied


def test_pad_to_square_centres():
    out = pad_to_square(np.full((40, 80, 3), 9, np.uint8))
    assert out.shape == (80, 80, 3)
    assert out[0].sum() == 0 and out[40, 0, 0] == 9


@pytest.mark.parametrize("shape", [(100, 150), (200, 90), (64, 64)])
def test_preprocess_output_contract(shape):
    cfg = PreprocessingConfig(image_size=64)
    rng = np.random.default_rng(1)
    img = np.stack([rng.integers(30, 255, shape).astype(np.uint8)] * 3, axis=-1)
    out = preprocess_array(img, cfg)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8


def test_preprocessing_is_deterministic(tmp_path):
    path = tmp_path / "a.png"
    Image.fromarray(synthetic_image(1, np.random.default_rng(3))).save(path)
    cfg = PreprocessingConfig(image_size=64)
    np.testing.assert_array_equal(preprocess_image(path, cfg), preprocess_image(path, cfg))


def test_crop_can_be_disabled():
    cfg = PreprocessingConfig(image_size=64, pad_to_square=False, crop=CropConfig(enabled=False))
    img = synthetic_image(0, np.random.default_rng(0), size=128, pad=30)
    expected = preprocess_array(img, cfg)
    assert expected.shape == (64, 64, 3)
