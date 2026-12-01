"""Synthetic MRI-like images and tiny datasets for tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def synthetic_image(
    label: int, rng: np.random.Generator, size: int = 96, pad: int | None = None
) -> np.ndarray:
    """Black background, grey brain ellipse; label 1 adds a bright blob (the 'tumor')."""
    pad = size // 8 if pad is None else pad
    canvas = np.zeros((size, size), dtype=np.uint8)
    centre = (size // 2 + int(rng.integers(-3, 4)), size // 2 + int(rng.integers(-3, 4)))
    axes = (size // 2 - pad, size // 2 - pad - int(rng.integers(0, max(size // 16, 1))))
    cv2.ellipse(canvas, centre, axes, 0, 0, 360, int(rng.integers(100, 140)), -1)
    noise = rng.normal(0, 6, canvas.shape)
    canvas = np.clip(canvas + noise * (canvas > 0), 0, 255).astype(np.uint8)
    if label == 1:
        blob = (
            int(rng.integers(size // 3, 2 * size // 3)),
            int(rng.integers(size // 3, 2 * size // 3)),
        )
        cv2.circle(canvas, blob, int(rng.integers(5, 10)), 235, -1)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    return np.stack([canvas] * 3, axis=-1)


def write_dataset(root: Path, per_class: int = 20, seed: int = 0, extras: bool = True) -> Path:
    """Create ``root/{no,yes}`` with synthetic JPEGs plus a corrupt file, a non-image and a copy."""
    rng = np.random.default_rng(seed)
    for label, name in enumerate(["no", "yes"]):
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            image = synthetic_image(label, rng)
            cv2.imwrite(str(folder / f"{name}_{i:03d}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if extras:
        (root / "yes" / "broken.jpg").write_bytes(b"this is not a jpeg")
        (root / "no" / "notes.txt").write_text("not an image")
        source = root / "yes" / "yes_000.jpg"
        (root / "yes" / "yes_000_copy.jpg").write_bytes(source.read_bytes())
    return root


def make_arrays(
    n_per_class: int = 20, size: int = 64, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocessed-like arrays ``(X uint8, y)`` for model tests."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label in (0, 1):
        for _ in range(n_per_class):
            img = synthetic_image(label, rng, size=size)
            X.append(img)
            y.append(label)
    X, y = np.stack(X), np.asarray(y)
    order = rng.permutation(len(y))
    return X[order], y[order]
