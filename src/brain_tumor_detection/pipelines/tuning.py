"""Budgeted random-search hyperparameter tuning, scored on validation data only."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd

from brain_tumor_detection.config import Config
from brain_tumor_detection.data.dataset import prepare_data
from brain_tumor_detection.logger import get_logger
from brain_tumor_detection.pipelines.tracking import Tracker
from brain_tumor_detection.pipelines.training import train_model, with_overrides
from brain_tumor_detection.utils import write_json

logger = get_logger(__name__)

# search-space key -> (config section, key) per model
PARAM_TARGETS: dict[str, dict[str, tuple[str, str]]] = {
    "cnn": {
        "learning_rate": ("training", "learning_rate"),
        "batch_size": ("training", "batch_size"),
        "dropout": ("cnn", "dropout"),
        "dense_units": ("cnn", "dense_units"),
        "optimizer": ("training", "optimizer"),
    },
    "vgg16": {
        "learning_rate": ("training", "learning_rate"),
        "batch_size": ("training", "batch_size"),
        "dropout": ("vgg16", "dropout"),
        "dense_units": ("vgg16", "dense_units"),
        "finetune_layers": ("vgg16", "finetune_layers"),
        "stage2_learning_rate": ("training", "stage2_learning_rate"),
        "optimizer": ("training", "optimizer"),
    },
}


def sample_trials(space: dict[str, list[Any]], n_trials: int, seed: int) -> list[dict[str, Any]]:
    """Sample up to ``n_trials`` distinct configurations (grid is exhausted if smaller)."""
    keys = sorted(space)
    total = 1
    for key in keys:
        total *= len(space[key])
    rng = random.Random(seed)
    trials: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    while len(trials) < min(n_trials, total):
        trial = {k: rng.choice(space[k]) for k in keys}
        signature = tuple(trial[k] for k in keys)
        if signature not in seen:
            seen.add(signature)
            trials.append(trial)
    return trials


def tune(
    model: str,
    cfg: Config,
    data_dir: str | Path | None = None,
    n_trials: int | None = None,
    space: dict[str, list[Any]] | None = None,
) -> pd.DataFrame:
    """Run a random search and return a table ranked by validation ROC-AUC.

    The test split is never read here. Trial models are not kept; re-train the winner with
    ``scripts/train.py`` using the reported settings.
    """
    space = space or cfg.tuning.search_space
    targets = PARAM_TARGETS[model]
    unknown = set(space) - set(targets)
    if unknown:
        raise ValueError(f"Search-space keys {sorted(unknown)} are not valid for '{model}'")
    n_trials = n_trials or cfg.tuning.n_trials
    prepared = prepare_data(cfg, data_dir)
    out_dir = cfg.path("models_dir").parent / "tuning" / model
    rows: list[dict[str, Any]] = []

    with Tracker(cfg, f"tuning-{model}") as parent:
        parent.log_params({"model": model, "n_trials": n_trials, "search_space": space})
        for i, trial in enumerate(sample_trials(space, n_trials, cfg.project.seed), start=1):
            sections: dict[str, dict[str, Any]] = {}
            for key, value in trial.items():
                section, name = targets[key]
                sections.setdefault(section, {})[name] = value
            trial_cfg = with_overrides(cfg, **sections)
            logger.info("Trial %d/%d: %s", i, n_trials, trial)
            meta = train_model(
                model,
                trial_cfg,
                prepared=prepared,
                output_dir=out_dir / f"trial_{i:02d}",
                run_name=f"tune-{model}-{i:02d}",
                track=False,
                save_plots=False,
            )
            val = meta["validation_metrics"]
            rows.append(
                {
                    "trial": i,
                    **trial,
                    "val_roc_auc": val["roc_auc"],
                    "val_recall": val["recall"],
                    "val_specificity": val["specificity"],
                    "val_accuracy": val["accuracy"],
                    "epochs_run": meta["epochs_run"],
                }
            )
            parent.log_metrics(
                {"val_roc_auc": val["roc_auc"] or 0.0, "val_recall": val["recall"]}, step=i
            )

    table = (
        pd.DataFrame(rows)
        .sort_values(["val_roc_auc", "val_recall"], ascending=False)
        .reset_index(drop=True)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "tuning_results.csv", index=False)
    write_json(out_dir / "best_params.json", {k: table.loc[0, k] for k in space})
    return table
