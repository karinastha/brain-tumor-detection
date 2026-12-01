"""Download (or register) the MRI dataset.

Examples:
    python scripts/download_data.py
    python scripts/download_data.py --source local --path C:/downloads/archive.zip
"""

from __future__ import annotations

import argparse
import sys

from brain_tumor_detection.cli import add_common_arguments, config_from_args
from brain_tumor_detection.data.ingestion import (
    DatasetDownloadError,
    DatasetNotFoundError,
    acquire_dataset,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    add_common_arguments(parser)
    parser.add_argument("--source", choices=["auto", "kaggle", "local"], default="auto")
    parser.add_argument("--path", help="Archive (.zip) or folder for --source local")
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    try:
        root = acquire_dataset(cfg, args.source, args.path, args.force)
    except (DatasetDownloadError, DatasetNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Dataset root: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
