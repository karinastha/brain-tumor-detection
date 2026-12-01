"""Optional random-search hyperparameter tuning (validation data only).

Example:
    python scripts/tune.py --model cnn --trials 6
"""

from __future__ import annotations

import argparse
import sys

from brain_tumor_detection.cli import add_common_arguments, config_from_args
from brain_tumor_detection.data.ingestion import DatasetNotFoundError
from brain_tumor_detection.models import MODEL_NAMES
from brain_tumor_detection.pipelines.tuning import tune


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_common_arguments(parser)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument(
        "--trials", type=int, default=None, help="Budget (default: tuning.n_trials)"
    )
    parser.add_argument("--data-dir", help="Dataset root containing one folder per class")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    try:
        table = tune(args.model, cfg, args.data_dir, args.trials)
    except (DatasetNotFoundError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
