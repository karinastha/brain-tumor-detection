from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from helpers import make_arrays

from brain_tumor_detection.data.dataset import (
    assert_no_leakage,
    compute_class_weights,
    make_dataset,
    make_splits,
    split_arrays,
)
from brain_tumor_detection.data.validation import validate_dataset


@pytest.fixture()
def manifest(dataset_dir, cfg):
    return validate_dataset(dataset_dir, cfg).manifest


def test_splits_are_stratified_and_complete(manifest, cfg):
    frame = make_splits(manifest, cfg)
    assert len(frame) == manifest["valid"].sum()
    for name in ("train", "val", "test"):
        assert set(frame.loc[frame["split"] == name, "label"]) == {0, 1}
    assert frame["split"].value_counts()["train"] > frame["split"].value_counts()["test"]


def test_duplicates_never_cross_splits(manifest, cfg):
    frame = make_splits(manifest, cfg)
    original = frame[frame["path"] == "yes/yes_000.jpg"]["split"].item()
    copy = frame[frame["path"] == "yes/yes_000_copy.jpg"]["split"].item()
    assert original == copy
    assert_no_leakage(frame)


def test_splits_are_reproducible_and_seed_dependent(manifest, cfg):
    from dataclasses import replace

    a = make_splits(manifest, cfg)["split"].tolist()
    assert make_splits(manifest, cfg)["split"].tolist() == a
    other = replace(cfg, project=replace(cfg.project, seed=7))
    assert make_splits(manifest, other)["split"].tolist() != a


def test_leakage_check_detects_violations(manifest, cfg):
    frame = make_splits(manifest, cfg)
    duplicated = frame[frame["path"] == "yes/yes_000.jpg"].index[0]
    other_split = "test" if frame.loc[duplicated, "split"] != "test" else "val"
    frame.loc[frame["path"] == "yes/yes_000_copy.jpg", "split"] = other_split
    with pytest.raises(AssertionError):
        assert_no_leakage(frame)


def test_split_arrays_validates_alignment():
    X, y = make_arrays(5, 32)
    table = pd.DataFrame({"label": y[::-1], "split": ["train"] * len(y)})
    with pytest.raises(ValueError):
        split_arrays(X, y, table)


def test_class_weights_balance_classes():
    weights = compute_class_weights(np.array([0] * 10 + [1] * 30), 2)
    assert weights[0] > weights[1]
    assert weights[0] * 10 == pytest.approx(weights[1] * 30)


def _collect(ds):
    return np.concatenate([x.numpy() for x, _ in ds])


def test_only_training_dataset_is_augmented(cfg):
    X, y = make_arrays(8, 64)
    val_ds = make_dataset(X, y, 8, training=False, cfg=cfg)
    np.testing.assert_array_equal(_collect(val_ds), X.astype("float32"))
    np.testing.assert_array_equal(_collect(val_ds), _collect(val_ds))

    train_ds = make_dataset(X, y, 8, training=True, cfg=cfg)
    batch = _collect(train_ds)
    assert batch.shape == X.shape
    assert batch.min() >= 0 and batch.max() <= 255
    assert not np.array_equal(np.sort(batch.ravel()), np.sort(X.astype("float32").ravel()))
