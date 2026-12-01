from __future__ import annotations

import pytest

from brain_tumor_detection.pipelines.training import with_overrides
from brain_tumor_detection.pipelines.tuning import PARAM_TARGETS, sample_trials, tune


def test_sample_trials_respects_budget_and_is_reproducible():
    space = {"learning_rate": [1e-3, 3e-4, 1e-4], "dropout": [0.3, 0.5], "batch_size": [8, 16]}
    first = sample_trials(space, 5, seed=1)
    assert len(first) == 5 and len({tuple(sorted(t.items())) for t in first}) == 5
    assert sample_trials(space, 5, seed=1) == first
    assert sample_trials(space, 5, seed=2) != first


def test_sample_trials_exhausts_small_grids():
    assert len(sample_trials({"dropout": [0.3, 0.5]}, 10, seed=0)) == 2


def test_search_space_keys_map_to_config_fields(cfg):
    for model, targets in PARAM_TARGETS.items():
        for section, key in targets.values():
            assert hasattr(getattr(cfg, section), key), (model, section, key)


def test_with_overrides_does_not_mutate_original(cfg):
    updated = with_overrides(cfg, training={"batch_size": 3}, cnn={"dropout": 0.1})
    assert updated.training.batch_size == 3 and updated.cnn.dropout == 0.1
    assert cfg.training.batch_size == 8 and cfg.cnn.dropout == 0.4


def test_tune_rejects_unknown_parameters(cfg):
    with pytest.raises(ValueError, match="not valid"):
        tune("cnn", cfg, space={"finetune_layers": [2]})
