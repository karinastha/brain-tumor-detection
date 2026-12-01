"""Evaluate trained models on the held-out test split and write comparison reports.

Example:
    python scripts/evaluate.py                 # all trained models
    python scripts/evaluate.py --model vgg16
"""

from __future__ import annotations

import argparse
import sys

from brain_tumor_detection.cli import add_common_arguments, config_from_args
from brain_tumor_detection.data.ingestion import DatasetNotFoundError
from brain_tumor_detection.evaluation.report import evaluate_models
from brain_tumor_detection.models import MODEL_NAMES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--model", choices=MODEL_NAMES, action="append", help="Repeatable; default all"
    )
    parser.add_argument("--data-dir", help="Dataset root containing one folder per class")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    try:
        out = evaluate_models(cfg, args.model, args.data_dir)
    except (DatasetNotFoundError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Comparison written to {out['comparison']}")
    print(f"Preferred by validation metrics: {out['recommended_by_validation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
