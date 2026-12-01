from __future__ import annotations

import pytest
import yaml

from brain_tumor_detection.config import load_config


def test_defaults_load_from_repo_config():
    cfg = load_config()
    assert cfg.preprocessing.image_size == 224
    assert cfg.data.class_names == ["no", "yes"]
    assert cfg.positive_label == 1
    assert abs(cfg.split.train + cfg.split.val + cfg.split.test - 1) < 1e-9


def test_environment_override_is_typed():
    cfg = load_config(environ={"BTD__TRAINING__EPOCHS": "3", "BTD__MLFLOW__ENABLED": "false"})
    assert cfg.training.epochs == 3
    assert cfg.mlflow.enabled is False


def test_explicit_overrides_win():
    cfg = load_config(overrides={"training": {"batch_size": 4}})
    assert cfg.training.batch_size == 4


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"training": {"epoochs": 3}}))
    with pytest.raises(ValueError, match="Unknown configuration key"):
        load_config(path)


def test_split_fractions_must_sum_to_one(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"split": {"train": 0.5, "val": 0.2, "test": 0.2}}))
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_config(path)


def test_wrong_type_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"training": {"batch_size": "many"}}))
    with pytest.raises(ValueError, match="batch_size"):
        load_config(path)


def test_missing_explicit_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_unquoted_yaml_booleans_in_class_names_are_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("data:\n  class_names: [no, yes]\n  positive_class: yes\n")
    with pytest.raises(ValueError, match="quote"):
        load_config(path)


def test_paths_resolve_against_root(cfg):
    assert cfg.path("models_dir") == cfg.root / "artifacts" / "models"
    assert "root" not in cfg.to_dict()
