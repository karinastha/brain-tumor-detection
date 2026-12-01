"""Validate the dataset, preprocess images and create leakage-safe splits.

Writes data/processed/manifest.csv, dataset_metadata.json, the cached arrays and
data/splits/splits.csv.
"""

from __future__ import annotations

import argparse
import json
import sys

from brain_tumor_detection.cli import add_common_arguments, config_from_args
from brain_tumor_detection.data.dataset import prepare_data
from brain_tumor_detection.data.ingestion import DatasetNotFoundError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--data-dir", help="Dataset root containing one folder per class")
    parser.add_argument("--force", action="store_true", help="Rebuild cached arrays and splits")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    try:
        splits, table, fingerprint = prepare_data(cfg, args.data_dir, force=args.force)
    except (DatasetNotFoundError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    summary = {
        "dataset_fingerprint": fingerprint,
        "split_sizes": {k: int(len(v[1])) for k, v in splits.items()},
        "class_counts_per_split": {
            k: {cfg.data.class_names[i]: int((v[1] == i).sum()) for i in range(cfg.num_classes)}
            for k, v in splits.items()
        },
        "image_shape": list(splits["train"][0].shape[1:]),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
