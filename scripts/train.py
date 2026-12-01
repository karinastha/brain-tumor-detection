"""Train the custom CNN and/or VGG16 transfer-learning model.

Examples:
    python scripts/train.py --smoke --model cnn      # quick end-to-end check
    python scripts/train.py --model cnn
    python scripts/train.py --model vgg16
    python scripts/train.py --model all --set training.epochs=20
"""

from __future__ import annotations

import argparse
import sys

from brain_tumor_detection.cli import add_common_arguments, config_from_args
from brain_tumor_detection.data.dataset import prepare_data
from brain_tumor_detection.data.ingestion import DatasetNotFoundError
from brain_tumor_detection.models import MODEL_NAMES
from brain_tumor_detection.pipelines.training import train_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_common_arguments(parser)
    parser.add_argument("--model", choices=[*MODEL_NAMES, "all"], required=True)
    parser.add_argument("--data-dir", help="Dataset root containing one folder per class")
    parser.add_argument(
        "--smoke", action="store_true", help="Tiny subset, 1 epoch; saved under _smoke/"
    )
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    names = list(MODEL_NAMES) if args.model == "all" else [args.model]
    try:
        prepared = prepare_data(cfg, args.data_dir)
    except (DatasetNotFoundError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for name in names:
        train_model(
            name, cfg, smoke=args.smoke, prepared=prepared, track=False if args.no_mlflow else None
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
