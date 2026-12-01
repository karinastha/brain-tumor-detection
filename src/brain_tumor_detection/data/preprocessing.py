"""Reusable image preprocessing shared by training and inference."""

from __future__ import annotations

import hashlib
import io
import json
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from brain_tumor_detection.config import Config, CropConfig, PreprocessingConfig
from brain_tumor_detection.logger import get_logger

logger = get_logger(__name__)

ImageSource = str | Path | bytes | Image.Image | np.ndarray


class InvalidImageError(ValueError):
    """Raised when an input cannot be decoded as a usable image."""


def load_image(source: ImageSource, min_side: int = 32) -> np.ndarray:
    """Load an image as an RGB ``uint8`` array of shape (H, W, 3).

    Accepts a path, raw bytes, a PIL image or an array. Grayscale, palette, RGBA and 16-bit
    images are converted to RGB. Raises :class:`InvalidImageError` for unusable input.
    """
    try:
        if isinstance(source, np.ndarray):
            img = Image.fromarray(source)
        elif isinstance(source, Image.Image):
            img = source
        elif isinstance(source, bytes | bytearray):
            img = Image.open(io.BytesIO(bytes(source)))
        else:
            img = Image.open(Path(source))
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img.load()
        img = ImageOps.exif_transpose(img)
        if img.mode in {"I;16", "I;16L", "I;16B", "I", "F"}:
            arr = np.asarray(img, dtype=np.float64)
            span = max(float(arr.max() - arr.min()), 1.0)
            img = Image.fromarray(((arr - arr.min()) / span * 255).astype(np.uint8))
        elif img.mode in {"RGBA", "LA", "PA"}:
            background = Image.new("RGB", img.size, (0, 0, 0))
            background.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[-1])
            img = background
        array = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        TypeError,
        FileNotFoundError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise InvalidImageError(f"Cannot read image: {type(exc).__name__}: {exc}") from exc
    if array.ndim != 3 or min(array.shape[:2]) < min_side:
        raise InvalidImageError(
            f"Image too small or malformed (shape {array.shape}); minimum side is {min_side}px."
        )
    return array


def crop_brain(img: np.ndarray, cfg: CropConfig) -> tuple[np.ndarray, bool]:
    """Crop the brain region using the extreme points of the largest contour.

    Returns ``(image, applied)``. If no sensible region is found the original image is
    returned with ``applied=False`` (safe fallback).
    """
    height, width = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kernel = cfg.blur_kernel if cfg.blur_kernel % 2 == 1 else cfg.blur_kernel + 1
    gray = cv2.GaussianBlur(gray, (kernel, kernel), 0)
    thresh = cv2.threshold(gray, cfg.threshold, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=cfg.morph_iterations)
    thresh = cv2.dilate(thresh, None, iterations=cfg.morph_iterations)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, False
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    pad = cfg.add_pixels
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, width), min(y + h + pad, height)
    if (x1 - x0) * (y1 - y0) < cfg.min_area_ratio * width * height or min(x1 - x0, y1 - y0) < 16:
        return img, False
    return img[y0:y1, x0:x1].copy(), True


def pad_to_square(img: np.ndarray) -> np.ndarray:
    """Pad with black to a square canvas, centring the image."""
    height, width = img.shape[:2]
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    canvas = np.zeros((side, side, 3), dtype=img.dtype)
    canvas[top : top + height, left : left + width] = img
    return canvas


def resize_image(img: np.ndarray, size: int) -> np.ndarray:
    """Resize to ``size`` x ``size`` using an interpolation suited to the scale change."""
    shrinking = img.shape[0] > size or img.shape[1] > size
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interpolation)


def preprocess_array(img: np.ndarray, cfg: PreprocessingConfig) -> np.ndarray:
    """Crop (optional), pad (optional) and resize an RGB array to the model input size."""
    if cfg.crop.enabled:
        img, _ = crop_brain(img, cfg.crop)
    if cfg.pad_to_square:
        img = pad_to_square(img)
    return resize_image(img, cfg.image_size)


def preprocess_image(source: ImageSource, cfg: PreprocessingConfig, min_side: int = 32) -> np.ndarray:
    """Full preprocessing used identically at training and inference time.

    Returns a ``uint8`` RGB array (``image_size``, ``image_size``, 3). Pixel normalisation is
    part of each model (``Rescaling`` for the CNN, the official VGG16 transform for VGG16),
    so model inputs are always raw 0-255 pixels.
    """
    return preprocess_array(load_image(source, min_side=min_side), cfg)


def preprocessing_signature(cfg: Config) -> str:
    """Hash of everything that influences preprocessed pixels (used as cache key)."""
    payload = json.dumps(asdict(cfg.preprocessing), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def build_arrays(
    manifest: pd.DataFrame, root: Path, cfg: Config
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess every valid manifest row into ``(X uint8, y int)`` arrays (row order kept)."""
    valid = manifest[manifest["valid"]]
    images, labels = [], []
    for row in valid.itertuples():
        images.append(preprocess_image(root / row.path, cfg.preprocessing, cfg.data.min_image_side))
        labels.append(int(row.label))
    return np.stack(images), np.asarray(labels, dtype=np.int64)


def cache_path(cfg: Config, fingerprint: str) -> Path:
    """Location of the cached preprocessed arrays."""
    name = f"arrays_{fingerprint}_{preprocessing_signature(cfg)}.npz"
    return cfg.path("processed_dir") / name


def load_or_build_arrays(
    manifest: pd.DataFrame, root: Path, cfg: Config, fingerprint: str, force: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached preprocessed arrays or build and cache them."""
    path = cache_path(cfg, fingerprint)
    valid_rows = int(manifest["valid"].sum())
    if path.is_file() and not force:
        with np.load(path) as data:
            if len(data["y"]) == valid_rows:
                logger.info("Loaded preprocessed arrays from %s", path.name)
                return data["X"], data["y"]
    logger.info("Preprocessing %d images (size=%d)...", valid_rows, cfg.preprocessing.image_size)
    X, y = build_arrays(manifest, root, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, y=y)
    return X, y


def describe_preprocessing(cfg: Config) -> dict[str, Any]:
    """Preprocessing configuration stored with each model artifact."""
    return asdict(cfg.preprocessing)
