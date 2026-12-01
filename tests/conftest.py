from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import pytest  # noqa: E402
from helpers import make_arrays, write_dataset  # noqa: E402

from brain_tumor_detection.config import Config, load_config  # noqa: E402

TEST_SIZE = 64


@pytest.fixture()
def cfg(tmp_path: Path) -> Config:
    """Small, fast configuration rooted in a temporary directory."""
    config = load_config(
        overrides={
            "preprocessing": {"image_size": TEST_SIZE},
            "cnn": {"filters": [8, 16], "dense_units": 8},
            "vgg16": {"weights": None, "dense_units": 8},
            "training": {
                "epochs": 2,
                "stage1_epochs": 1,
                "stage2_epochs": 1,
                "batch_size": 8,
                "smoke_samples": 16,
            },
            "mlflow": {"enabled": False},
        }
    )
    return replace(config, root=tmp_path)


@pytest.fixture()
def dataset_dir(tmp_path: Path) -> Path:
    return write_dataset(tmp_path / "raw_ds", per_class=20)


@pytest.fixture(scope="session")
def trained_models(tmp_path_factory) -> tuple[Config, Path]:
    """Train a tiny CNN once per session on synthetic data; returns (cfg, models_dir)."""
    from brain_tumor_detection.data.dataset import split_arrays
    from brain_tumor_detection.pipelines.training import train_model

    root = tmp_path_factory.mktemp("project")
    config = replace(
        load_config(
            overrides={
                "preprocessing": {"image_size": TEST_SIZE},
                "cnn": {"filters": [8, 16], "dense_units": 8},
                "training": {"epochs": 2, "batch_size": 8},
                "mlflow": {"enabled": False},
            }
        ),
        root=root,
    )
    X, y = make_arrays(20, TEST_SIZE)
    import pandas as pd

    table = pd.DataFrame({"label": y, "split": ["train"] * len(y)})
    # Stratified-by-construction split of the shuffled arrays.
    for name, idx in _stratified(y, {"val": 6, "test": 6}).items():
        table.loc[idx, "split"] = name
    prepared = (split_arrays(X, y, table), table, "synthetic")
    train_model("cnn", config, prepared=prepared, track=False)
    return config, config.path("models_dir")


def _stratified(y, sizes: dict[str, int]) -> dict[str, list[int]]:
    import numpy as np

    out: dict[str, list[int]] = {k: [] for k in sizes}
    for label in (0, 1):
        idx = list(np.flatnonzero(y == label))
        cursor = 0
        for name, n in sizes.items():
            take = n // 2
            out[name] += idx[cursor : cursor + take]
            cursor += take
    return out
