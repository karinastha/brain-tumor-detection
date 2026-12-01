"""Dataset acquisition: Kaggle REST download, manual archives and directory discovery."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from brain_tumor_detection.config import Config
from brain_tumor_detection.logger import get_logger

logger = get_logger(__name__)

KAGGLE_DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/{owner}/{slug}"
KAGGLE_DATASET_PAGE = "https://www.kaggle.com/datasets/{owner}/{slug}"
CHUNK = 1 << 20


class DatasetNotFoundError(RuntimeError):
    """Raised when no dataset with the expected structure can be located."""


class DatasetDownloadError(RuntimeError):
    """Raised when the dataset cannot be downloaded."""


def dataset_dir(cfg: Config) -> Path:
    """Directory where the dataset is stored after acquisition."""
    return cfg.path("raw_dir") / cfg.data.dataset_name


def kaggle_credentials(environ: dict[str, str] | None = None) -> dict[str, str] | None:
    """Read Kaggle credentials from the environment or ``~/.kaggle/kaggle.json``.

    Returns a dict with an ``Authorization`` header value, or ``None`` when no credentials exist.
    Credentials are never logged.
    """
    env = os.environ if environ is None else environ
    if env.get("KAGGLE_API_TOKEN"):
        return {"Authorization": f"Bearer {env['KAGGLE_API_TOKEN']}"}
    username, key = env.get("KAGGLE_USERNAME"), env.get("KAGGLE_KEY")
    if not (username and key):
        config_dir = Path(env.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
        file = config_dir / "kaggle.json"
        if file.is_file():
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
                username, key = data.get("username"), data.get("key")
            except (OSError, json.JSONDecodeError):
                logger.warning("Could not read Kaggle credentials file.")
    if username and key:
        token = base64.b64encode(f"{username}:{key}".encode()).decode()
        return {"Authorization": f"Basic {token}"}
    return None


def download_from_kaggle(cfg: Config, destination: Path, timeout: int = 60) -> Path:
    """Download the dataset archive through the Kaggle REST API.

    Uses credentials when available; public datasets can also be downloaded anonymously.
    """
    url = KAGGLE_DOWNLOAD_URL.format(owner=cfg.data.kaggle_owner, slug=cfg.data.kaggle_slug)
    headers = {"User-Agent": "brain-tumor-detection/0.1"}
    credentials = kaggle_credentials()
    if credentials:
        headers.update(credentials)
        logger.info("Downloading dataset from Kaggle using configured credentials.")
    else:
        logger.info("Downloading dataset from Kaggle anonymously (no credentials found).")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out, CHUNK)
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        raise DatasetDownloadError(_download_help(cfg, f"HTTP {exc.code}")) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise DatasetDownloadError(_download_help(cfg, str(exc))) from exc
    if not zipfile.is_zipfile(tmp):
        tmp.unlink(missing_ok=True)
        raise DatasetDownloadError(_download_help(cfg, "response was not a zip archive"))
    tmp.replace(destination)
    return destination


def _download_help(cfg: Config, reason: str) -> str:
    page = KAGGLE_DATASET_PAGE.format(owner=cfg.data.kaggle_owner, slug=cfg.data.kaggle_slug)
    return (
        f"Dataset download failed ({reason}). Either set KAGGLE_USERNAME/KAGGLE_KEY "
        "(or KAGGLE_API_TOKEN, or create ~/.kaggle/kaggle.json) and retry, or download the "
        f"archive manually from {page} and run: "
        "python scripts/download_data.py --source local --path <archive.zip or folder>"
    )


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _archive_prefix(names: list[str], cfg: Config) -> PurePosixPath:
    """Choose the archive folder that directly contains the class folders.

    The Kaggle archive contains the images twice (``brain_tumor_dataset/{yes,no}`` and
    top-level ``{yes,no}``); only the configured dataset folder is extracted so that the
    duplicate copy never enters the pipeline.
    """
    classes = {c.lower() for c in cfg.data.class_names}
    parents: dict[PurePosixPath, set[str]] = {}
    for name in names:
        parts = PurePosixPath(name).parts
        for i in range(len(parts) - 1):
            if parts[i].lower() in classes:
                parents.setdefault(PurePosixPath(*parts[:i]), set()).add(parts[i].lower())
    complete = [p for p, found in parents.items() if found == classes]
    if not complete:
        raise DatasetNotFoundError(
            f"Archive does not contain class folders {cfg.data.class_names}."
        )
    preferred = [p for p in complete if p.name == cfg.data.dataset_folder]
    return min(preferred or complete, key=lambda p: len(p.parts))


def extract_archive(archive: Path, destination: Path, cfg: Config) -> Path:
    """Safely extract the class folders of ``archive`` into ``destination``."""
    destination.mkdir(parents=True, exist_ok=True)
    dest_resolved = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        prefix = _archive_prefix(zf.namelist(), cfg)
        skipped = 0
        for info in zf.infolist():
            if info.is_dir():
                continue
            member = PurePosixPath(info.filename)
            try:
                relative = member.relative_to(prefix)
            except ValueError:
                skipped += 1
                continue
            target = (destination / Path(*relative.parts)).resolve()
            if not target.is_relative_to(dest_resolved):
                raise DatasetDownloadError(f"Unsafe path in archive: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
    if skipped:
        logger.info("Skipped %d archive members outside '%s' (duplicate copies).", skipped, prefix)
    return destination


def locate_dataset_root(search_dir: Path, cfg: Config) -> Path:
    """Find the directory that directly contains one sub-folder per class (case-insensitive)."""
    classes = {c.lower() for c in cfg.data.class_names}
    if not search_dir.is_dir():
        raise DatasetNotFoundError(f"Dataset directory does not exist: {search_dir}")
    candidates: list[Path] = []
    for directory in [search_dir, *(p for p in search_dir.rglob("*") if p.is_dir())]:
        children = {c.name.lower() for c in directory.iterdir() if c.is_dir()}
        if classes <= children:
            candidates.append(directory)
    if not candidates:
        raise DatasetNotFoundError(
            f"No folder with class sub-folders {cfg.data.class_names} found under {search_dir}."
        )
    preferred = [c for c in candidates if c.name == cfg.data.dataset_folder]
    return min(preferred or candidates, key=lambda p: len(p.parts))


def write_provenance(cfg: Config, directory: Path, source: str, archive: Path | None) -> Path:
    """Record where the dataset came from (no credentials are stored)."""
    info = {
        "dataset": cfg.data.dataset_name,
        "source": source,
        "kaggle_page": KAGGLE_DATASET_PAGE.format(
            owner=cfg.data.kaggle_owner, slug=cfg.data.kaggle_slug
        ),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "archive_sha256": sha256_file(archive) if archive and archive.is_file() else None,
        "license_note": (
            "The uploader has not stated an explicit licence on Kaggle. Original authors and "
            "patient consent are not documented. Verify terms before any redistribution."
        ),
    }
    path = directory / "PROVENANCE.json"
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path


def acquire_dataset(
    cfg: Config,
    source: str = "auto",
    local_path: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Make the dataset available under ``data/raw`` and return its root directory.

    Args:
        cfg: Project configuration.
        source: ``auto`` (reuse existing, else Kaggle), ``kaggle`` or ``local``.
        local_path: Archive (.zip) or directory for ``source='local'``.
        force: Re-acquire even when the dataset already exists.
    """
    if source not in {"auto", "kaggle", "local"}:
        raise ValueError("source must be one of: auto, kaggle, local")
    target = dataset_dir(cfg)

    if source == "auto" and not force:
        try:
            root = locate_dataset_root(target, cfg)
            logger.info("Dataset already present at %s", root)
            return root
        except DatasetNotFoundError:
            pass

    if source == "local":
        if local_path is None:
            raise ValueError("--path is required when source='local'")
        local = Path(local_path)
        if local.is_dir():
            return locate_dataset_root(local, cfg)
        if not (local.is_file() and zipfile.is_zipfile(local)):
            raise DatasetNotFoundError(f"{local} is neither a directory nor a zip archive.")
        archive, origin = local, f"local archive ({local.name})"
    else:
        archive = cfg.path("raw_dir") / f"{cfg.data.dataset_name}.zip"
        if force or not archive.is_file():
            download_from_kaggle(cfg, archive)
        origin = "kaggle"

    if force and target.exists():
        shutil.rmtree(target)
    extract_archive(archive, target, cfg)
    write_provenance(cfg, target, origin, archive)
    root = locate_dataset_root(target, cfg)
    logger.info("Dataset ready at %s", root)
    return root


def resolve_dataset_root(cfg: Config, explicit: str | Path | None = None) -> Path:
    """Resolve the dataset root from an explicit path or the default raw directory."""
    if explicit:
        return locate_dataset_root(Path(explicit), cfg)
    try:
        return locate_dataset_root(dataset_dir(cfg), cfg)
    except DatasetNotFoundError as exc:
        raise DatasetNotFoundError(
            f"{exc} Run 'python scripts/download_data.py' first or pass --data-dir."
        ) from exc
