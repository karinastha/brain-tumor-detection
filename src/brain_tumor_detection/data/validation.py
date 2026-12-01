"""Dataset scanning and validation: structure, corrupt files, duplicates, statistics."""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from brain_tumor_detection.config import Config
from brain_tumor_detection.logger import get_logger

logger = get_logger(__name__)

# Raise instead of silently decoding decompression bombs.
Image.MAX_IMAGE_PIXELS = 100_000_000

MANIFEST_COLUMNS = [
    "path",
    "class_name",
    "label",
    "extension",
    "width",
    "height",
    "aspect_ratio",
    "mode",
    "format",
    "file_size",
    "sha256",
    "dhash",
    "mean_intensity",
    "std_intensity",
    "sharpness",
    "dark_fraction",
    "valid",
    "issue",
]


@dataclass
class ValidationReport:
    """Result of scanning a dataset directory."""

    manifest: pd.DataFrame
    summary: dict[str, Any]


def compute_dhash(gray: np.ndarray) -> int:
    """64-bit difference hash of a grayscale image."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    """Hamming distance between two integer hashes."""
    return (a ^ b).bit_count()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path, min_side: int) -> dict[str, Any]:
    """Decode one image and collect its properties. Never raises for bad files."""
    record: dict[str, Any] = {
        "width": None,
        "height": None,
        "aspect_ratio": None,
        "mode": None,
        "format": None,
        "file_size": path.stat().st_size,
        "sha256": None,
        "dhash": None,
        "mean_intensity": None,
        "std_intensity": None,
        "sharpness": None,
        "dark_fraction": None,
        "valid": False,
        "issue": "",
    }
    try:
        record["sha256"] = _file_sha256(path)
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as probe:
                probe.verify()
            with Image.open(path) as img:
                record["format"] = img.format
                record["mode"] = img.mode
                img.load()
                gray = np.asarray(img.convert("L"))
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        record["issue"] = f"corrupt: {type(exc).__name__}"
        return record

    height, width = gray.shape
    record.update(width=width, height=height, aspect_ratio=round(width / height, 4))
    if min(width, height) < min_side:
        record["issue"] = f"too_small: {width}x{height}"
        return record
    record.update(
        dhash=format(compute_dhash(gray), "016x"),
        mean_intensity=float(gray.mean()),
        std_intensity=float(gray.std()),
        sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        dark_fraction=float((gray < 10).mean()),
        valid=True,
    )
    return record


def _class_dirs(root: Path, class_names: list[str]) -> dict[str, Path]:
    by_lower = {d.name.lower(): d for d in root.iterdir() if d.is_dir()}
    missing = [c for c in class_names if c.lower() not in by_lower]
    if missing:
        raise FileNotFoundError(f"Missing class folder(s) {missing} in {root}")
    return {c: by_lower[c.lower()] for c in class_names}


def scan_dataset(root: str | Path, cfg: Config) -> pd.DataFrame:
    """Scan ``root`` (containing one folder per class) into a manifest DataFrame."""
    root = Path(root)
    allowed = {e.lower() for e in cfg.data.allowed_extensions}
    rows: list[dict[str, Any]] = []
    for label, class_name in enumerate(cfg.data.class_names):
        directory = _class_dirs(root, cfg.data.class_names)[class_name]
        for file in sorted(p for p in directory.rglob("*") if p.is_file()):
            if file.name.startswith("."):
                continue
            base = {
                "path": file.relative_to(root).as_posix(),
                "class_name": class_name,
                "label": label,
                "extension": file.suffix.lower(),
            }
            if file.suffix.lower() not in allowed:
                rows.append({**base, "file_size": file.stat().st_size, "valid": False,
                             "issue": f"unsupported_extension: {file.suffix or '(none)'}"})
                continue
            rows.append({**base, **inspect_image(file, cfg.data.min_image_side)})
    frame = pd.DataFrame(rows)
    for column in MANIFEST_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    frame = frame[MANIFEST_COLUMNS].copy()
    frame["valid"] = frame["valid"].astype(bool)
    return frame


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _thumbnail(path: Path, side: int = 64) -> np.ndarray | None:
    """Mean-centred, unit-norm grayscale thumbnail used to confirm near-duplicate candidates."""
    try:
        with Image.open(path) as img:
            gray = np.asarray(img.convert("L"), dtype=np.float32)
    except (OSError, ValueError):
        return None
    small = cv2.resize(gray, (side, side), interpolation=cv2.INTER_AREA).ravel()
    small -= small.mean()
    norm = np.linalg.norm(small)
    return small / norm if norm > 0 else None


def assign_duplicate_groups(
    frame: pd.DataFrame,
    near_hamming: int,
    root: Path | None = None,
    min_correlation: float = 0.95,
) -> pd.DataFrame:
    """Add ``group_id`` so that exact and near duplicates share one group.

    Groups are used by the splitter so duplicates never straddle train/val/test. Near-duplicate
    candidates (dHash distance <= ``near_hamming``) are confirmed by thumbnail correlation when
    ``root`` is given, because a coarse 64-bit hash alone also matches visually similar but
    different slices. Images without a hash (invalid) get their own singleton group.
    """
    frame = frame.copy().reset_index(drop=True)
    uf = _UnionFind(len(frame))
    first_by_sha: dict[str, int] = {}
    for idx, sha in frame["sha256"].items():
        if isinstance(sha, str):
            if sha in first_by_sha:
                uf.union(first_by_sha[sha], idx)
            else:
                first_by_sha[sha] = idx

    hashed = frame.index[frame["dhash"].notna()].tolist()
    thumbs: dict[int, np.ndarray | None] = {}
    if hashed:
        values = [int(frame.at[i, "dhash"], 16) for i in hashed]
        for a in range(len(hashed)):
            for b in range(a + 1, len(hashed)):
                if hamming(values[a], values[b]) > near_hamming:
                    continue
                i, j = hashed[a], hashed[b]
                if uf.find(i) == uf.find(j):
                    continue
                if root is not None:
                    for k in (i, j):
                        if k not in thumbs:
                            thumbs[k] = _thumbnail(root / frame.at[k, "path"])
                    if thumbs[i] is None or thumbs[j] is None:
                        continue
                    if float(thumbs[i] @ thumbs[j]) < min_correlation:
                        continue
                uf.union(i, j)

    roots = [uf.find(i) for i in range(len(frame))]
    frame["group_id"] = pd.factorize(pd.Series(roots))[0]
    frame["duplicate_of_exact"] = frame.duplicated(subset="sha256", keep="first") & frame[
        "sha256"
    ].notna()
    sizes = frame.groupby("group_id")["group_id"].transform("size")
    frame["in_duplicate_group"] = sizes > 1
    return frame


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    """Stable fingerprint of dataset content (file hashes, paths and labels)."""
    parts = sorted(
        f"{row.path}|{row.sha256}|{row.label}" for row in frame.itertuples() if row.sha256
    )
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def summarize(frame: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    """Aggregate statistics and detected problems."""
    valid = frame[frame["valid"]]
    counts = valid["class_name"].value_counts().reindex(cfg.data.class_names, fill_value=0)
    majority, minority = int(counts.max()), int(counts.min())
    group_sizes = frame.groupby("group_id").size()
    cross_class = (
        frame[frame["in_duplicate_group"]]
        .groupby("group_id")["label"]
        .nunique()
        .loc[lambda s: s > 1]
    )
    sizes = valid[["width", "height"]].astype(int)
    summary: dict[str, Any] = {
        "dataset_fingerprint": dataset_fingerprint(frame),
        "total_files": int(len(frame)),
        "valid_images": int(len(valid)),
        "invalid_images": int((~frame["valid"]).sum()),
        "issues": frame.loc[~frame["valid"], ["path", "issue"]].to_dict("records"),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "imbalance_ratio": round(majority / minority, 3) if minority else None,
        "minority_share": round(minority / max(int(counts.sum()), 1), 4),
        "formats": valid["format"].value_counts().to_dict(),
        "extensions": valid["extension"].value_counts().to_dict(),
        "modes": valid["mode"].value_counts().to_dict(),
        "unique_image_sizes": int(sizes.drop_duplicates().shape[0]),
        "width": _describe(sizes["width"]),
        "height": _describe(sizes["height"]),
        "aspect_ratio": _describe(valid["aspect_ratio"].astype(float)),
        "exact_duplicate_files": int(frame["duplicate_of_exact"].sum()),
        "duplicate_groups": int((group_sizes > 1).sum()),
        "images_in_duplicate_groups": int(frame["in_duplicate_group"].sum()),
        "cross_class_duplicate_groups": int(len(cross_class)),
        "patient_ids_available": False,
        "patient_level_split_possible": False,
    }
    return summary


def _describe(series: pd.Series) -> dict[str, float]:
    return {
        "min": float(series.min()),
        "median": float(series.median()),
        "mean": round(float(series.mean()), 3),
        "max": float(series.max()),
    }


def validate_dataset(root: str | Path, cfg: Config) -> ValidationReport:
    """Run the full validation: structure, corruption, duplicates, statistics."""
    root = Path(root)
    logger.info("Scanning dataset at %s", root)
    frame = scan_dataset(root, cfg)
    if frame.empty:
        raise ValueError(f"No files found under {root}")
    frame = assign_duplicate_groups(
        frame, cfg.data.near_duplicate_hamming, root, cfg.data.near_duplicate_min_correlation
    )
    summary = summarize(frame, cfg)
    summary["root"] = root.name
    logger.info(
        "Scanned %d files: %d valid, %d invalid, %d images in duplicate groups.",
        summary["total_files"],
        summary["valid_images"],
        summary["invalid_images"],
        summary["images_in_duplicate_groups"],
    )
    if summary["cross_class_duplicate_groups"]:
        logger.warning(
            "%d duplicate group(s) contain images with conflicting labels.",
            summary["cross_class_duplicate_groups"],
        )
    return ValidationReport(manifest=frame, summary=summary)


def save_report(report: ValidationReport, cfg: Config) -> tuple[Path, Path]:
    """Persist ``manifest.csv`` and ``dataset_metadata.json`` under the processed directory."""
    out_dir = cfg.path("processed_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    metadata_path = out_dir / "dataset_metadata.json"
    report.manifest.to_csv(manifest_path, index=False)
    metadata_path.write_text(json.dumps(report.summary, indent=2, default=str), encoding="utf-8")
    return manifest_path, metadata_path


def load_manifest(cfg: Config) -> pd.DataFrame:
    """Load the manifest written by :func:`save_report`."""
    path = cfg.path("processed_dir") / "manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run 'python scripts/preprocess.py' (it validates the dataset)."
        )
    return pd.read_csv(path)
