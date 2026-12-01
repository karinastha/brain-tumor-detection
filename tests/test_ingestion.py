from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from brain_tumor_detection.data.ingestion import (
    DatasetDownloadError,
    DatasetNotFoundError,
    acquire_dataset,
    extract_archive,
    kaggle_credentials,
    locate_dataset_root,
)


def _zip_with_duplicate_layout(path: Path) -> Path:
    """Mimics the Kaggle archive: images under brain_tumor_dataset/ and again at top level."""
    with zipfile.ZipFile(path, "w") as zf:
        for prefix in ("brain_tumor_dataset/", ""):
            for cls in ("no", "yes"):
                zf.writestr(f"{prefix}{cls}/img_{cls}.jpg", b"x")
    return path


def test_locate_root_is_case_insensitive(tmp_path, cfg):
    (tmp_path / "wrapper" / "NO").mkdir(parents=True)
    (tmp_path / "wrapper" / "Yes").mkdir()
    assert locate_dataset_root(tmp_path, cfg) == tmp_path / "wrapper"


def test_locate_root_missing_classes(tmp_path, cfg):
    (tmp_path / "only_no").mkdir()
    (tmp_path / "no").mkdir()
    with pytest.raises(DatasetNotFoundError):
        locate_dataset_root(tmp_path, cfg)


def test_extract_uses_only_configured_folder(tmp_path, cfg):
    archive = _zip_with_duplicate_layout(tmp_path / "ds.zip")
    out = extract_archive(archive, tmp_path / "out", cfg)
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == ["no/img_no.jpg", "yes/img_yes.jpg"]


def test_extract_rejects_zip_slip(tmp_path, cfg):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("ds/no/a.jpg", b"x")
        zf.writestr("ds/yes/b.jpg", b"x")
        zf.writestr("ds/no/../../../escape.txt", b"boom")
    out = tmp_path / "out"
    with pytest.raises(DatasetDownloadError, match="Unsafe path"):
        extract_archive(archive, out, cfg)
    assert not (tmp_path / "escape.txt").exists()


def test_acquire_from_local_archive_writes_provenance(cfg, tmp_path):
    archive = _zip_with_duplicate_layout(tmp_path / "ds.zip")
    root = acquire_dataset(cfg, "local", archive)
    assert (root / "no" / "img_no.jpg").is_file()
    assert (root.parent / "PROVENANCE.json").is_file() or (root / "PROVENANCE.json").is_file()


def test_acquire_local_requires_path(cfg):
    with pytest.raises(ValueError):
        acquire_dataset(cfg, "local")


def test_kaggle_credentials_from_environment():
    assert kaggle_credentials({"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"})[
        "Authorization"
    ].startswith("Basic ")
    assert kaggle_credentials({"KAGGLE_API_TOKEN": "t"})["Authorization"] == "Bearer t"
    assert kaggle_credentials({"KAGGLE_CONFIG_DIR": "/nonexistent-dir"}) is None
