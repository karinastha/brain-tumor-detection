"""Leakage-safe dataset splitting, class weights and ``tf.data`` pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from brain_tumor_detection.config import AugmentationConfig, Config
from brain_tumor_detection.logger import get_logger

logger = get_logger(__name__)

SPLITS = ("train", "val", "test")


def _take_fold(
    frame: pd.DataFrame, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out roughly ``fraction`` of rows, stratified by label, grouped by ``group_id``."""
    n_splits = max(2, round(1.0 / fraction))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    keep, held = next(splitter.split(frame, frame["label"], groups=frame["group_id"]))
    return keep, held


def make_splits(manifest: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Assign each valid image to train/val/test.

    Splitting is stratified by label and grouped by duplicate/near-duplicate cluster, so no
    exact or near duplicate crosses a split boundary. Patient identifiers are not available in
    this dataset, so patient-level separation cannot be guaranteed (documented limitation).
    """
    frame = manifest[manifest["valid"]].reset_index(drop=True).copy()
    if "group_id" not in frame:
        raise ValueError("manifest must contain 'group_id' (run validation first)")
    seed = cfg.project.seed
    rest_idx, test_idx = _take_fold(frame, cfg.split.test, seed)
    rest = frame.iloc[rest_idx]
    val_fraction = cfg.split.val / (cfg.split.train + cfg.split.val)
    train_pos, val_pos = _take_fold(rest, val_fraction, seed)
    frame["split"] = "train"
    frame.loc[rest.index[val_pos], "split"] = "val"
    frame.loc[test_idx, "split"] = "test"
    assert_no_leakage(frame)
    for name in SPLITS:
        counts = frame.loc[frame["split"] == name, "label"].value_counts().to_dict()
        if len(counts) < cfg.num_classes:
            raise ValueError(f"Split '{name}' is missing a class: {counts}")
    return frame


def assert_no_leakage(frame: pd.DataFrame) -> None:
    """Raise if any duplicate group or identical file hash appears in more than one split."""
    spread = frame.groupby("group_id")["split"].nunique()
    leaking = spread[spread > 1]
    if len(leaking):
        raise AssertionError(f"{len(leaking)} duplicate group(s) span multiple splits")
    if "sha256" in frame:
        by_hash = frame.dropna(subset=["sha256"]).groupby("sha256")["split"].nunique()
        if (by_hash > 1).any():
            raise AssertionError("identical files appear in multiple splits")


def _splits_meta(cfg: Config, fingerprint: str) -> dict[str, Any]:
    return {
        "fingerprint": fingerprint,
        "seed": cfg.project.seed,
        "ratios": [cfg.split.train, cfg.split.val, cfg.split.test],
        "near_duplicate_hamming": cfg.data.near_duplicate_hamming,
    }


def load_or_create_splits(
    manifest: pd.DataFrame, cfg: Config, fingerprint: str, force: bool = False
) -> pd.DataFrame:
    """Return the persisted split table, recreating it if the data or settings changed."""
    directory = cfg.path("splits_dir")
    csv_path, meta_path = directory / "splits.csv", directory / "splits_meta.json"
    meta = _splits_meta(cfg, fingerprint)
    if not force and csv_path.is_file() and meta_path.is_file():
        if json.loads(meta_path.read_text(encoding="utf-8")) == meta:
            frame = pd.read_csv(csv_path)
            if len(frame) == int(manifest["valid"].sum()):
                return frame
    frame = make_splits(manifest, cfg)
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Splits: %s", frame["split"].value_counts().to_dict())
    return frame


def split_arrays(
    X: np.ndarray, y: np.ndarray, splits: pd.DataFrame
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Slice arrays (built in manifest order of valid rows) by the split table."""
    if len(splits) != len(y):
        raise ValueError("split table and arrays have different lengths")
    if not np.array_equal(splits["label"].to_numpy(), y):
        raise ValueError("split table labels do not match array labels (stale cache?)")
    out = {}
    for name in SPLITS:
        mask = (splits["split"] == name).to_numpy()
        out[name] = (X[mask], y[mask])
    return out


def compute_class_weights(y: np.ndarray, num_classes: int) -> dict[int, float]:
    """Balanced class weights: ``n_samples / (n_classes * count)``."""
    counts = np.bincount(y, minlength=num_classes).astype(float)
    if (counts == 0).any():
        raise ValueError("every class needs at least one training sample")
    return {i: float(len(y) / (num_classes * counts[i])) for i in range(num_classes)}


def build_augmenter(cfg: AugmentationConfig, seed: int | None = None):
    """Keras augmentation block operating on raw 0-255 pixels; use only on training data."""
    import keras
    from keras import layers

    block = []
    if cfg.horizontal_flip:
        block.append(layers.RandomFlip("horizontal", seed=seed))
    if cfg.rotation_factor:
        block.append(
            layers.RandomRotation(cfg.rotation_factor, fill_mode="constant", fill_value=0.0, seed=seed)
        )
    if cfg.translation_factor:
        block.append(
            layers.RandomTranslation(
                cfg.translation_factor,
                cfg.translation_factor,
                fill_mode="constant",
                fill_value=0.0,
                seed=seed,
            )
        )
    if cfg.zoom_factor:
        block.append(
            layers.RandomZoom(cfg.zoom_factor, fill_mode="constant", fill_value=0.0, seed=seed)
        )
    if cfg.brightness_factor:
        block.append(
            layers.RandomBrightness(cfg.brightness_factor, value_range=(0, 255), seed=seed)
        )
    if cfg.contrast_factor:
        block.append(layers.RandomContrast(cfg.contrast_factor, seed=seed))
    return keras.Sequential(block, name="augmentation")


def make_dataset(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    training: bool,
    cfg: Config,
):
    """Build a batched ``tf.data.Dataset`` of ``(float32 0-255 images, float32 labels)``.

    Only ``training=True`` datasets are shuffled and augmented. Validation/test datasets are
    deterministic and un-augmented.
    """
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((X, y.astype("float32")))
    ds = ds.cache()
    if training:
        ds = ds.shuffle(
            min(cfg.training.shuffle_buffer, len(y)),
            seed=cfg.project.seed,
            reshuffle_each_iteration=True,
        )
    ds = ds.batch(batch_size)
    ds = ds.map(lambda x, t: (tf.cast(x, tf.float32), t), num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        augmenter = build_augmenter(cfg.augmentation, seed=cfg.project.seed)
        ds = ds.map(
            lambda x, t: (tf.clip_by_value(augmenter(x, training=True), 0.0, 255.0), t),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)


def prepare_data(cfg: Config, data_dir: str | Path | None = None, force: bool = False):
    """Validate (if needed), preprocess and split the dataset.

    Returns ``(splits_dict, split_table, fingerprint)`` where ``splits_dict`` maps split name
    to ``(X, y)`` arrays.
    """
    from brain_tumor_detection.data.ingestion import resolve_dataset_root
    from brain_tumor_detection.data.preprocessing import load_or_build_arrays
    from brain_tumor_detection.data.validation import save_report, validate_dataset

    root = resolve_dataset_root(cfg, data_dir)
    report = validate_dataset(root, cfg)
    save_report(report, cfg)
    fingerprint = report.summary["dataset_fingerprint"]
    X, y = load_or_build_arrays(report.manifest, root, cfg, fingerprint, force=force)
    table = load_or_create_splits(report.manifest, cfg, fingerprint, force=force)
    return split_arrays(X, y, table), table, fingerprint
