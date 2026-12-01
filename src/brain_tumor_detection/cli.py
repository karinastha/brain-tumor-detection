"""Shared CLI helpers for the scripts."""

from __future__ import annotations

import argparse
from typing import Any

import yaml

from brain_tumor_detection.config import Config, load_config


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Arguments shared by all scripts."""
    parser.add_argument(
        "--config", default=None, help="Path to a YAML config (default: configs/config.yaml)"
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Override a config value, e.g. --set training.epochs=5 (repeatable)",
    )


def config_from_args(args: argparse.Namespace) -> Config:
    """Load the configuration applying ``--set`` overrides."""
    overrides: dict[str, dict[str, Any]] = {}
    for item in args.overrides:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise SystemExit(f"Invalid --set '{item}'. Use SECTION.KEY=VALUE")
        dotted, value = item.split("=", 1)
        section, key = dotted.split(".", 1)
        overrides.setdefault(section, {})[key] = yaml.safe_load(value)
    return load_config(args.config, overrides=overrides)
