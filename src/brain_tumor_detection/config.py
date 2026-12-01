"""Typed, YAML-backed project configuration with environment-variable overrides."""

from __future__ import annotations

import os
import types
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

ENV_PREFIX = "BTD__"
ENV_ROOT = "BTD_PROJECT_ROOT"
ENV_CONFIG = "BTD_CONFIG"


@dataclass
class ProjectConfig:
    seed: int = 42


@dataclass
class PathsConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    splits_dir: str = "data/splits"
    models_dir: str = "artifacts/models"
    metrics_dir: str = "artifacts/metrics"
    plots_dir: str = "artifacts/plots"
    reports_dir: str = "artifacts/reports"
    mlruns_dir: str = "mlruns"


@dataclass
class DataConfig:
    dataset_name: str = "brain-mri-images-for-brain-tumor-detection"
    kaggle_owner: str = "navoneel"
    kaggle_slug: str = "brain-mri-images-for-brain-tumor-detection"
    dataset_folder: str = "brain_tumor_dataset"
    class_names: list[str] = field(default_factory=lambda: ["no", "yes"])
    positive_class: str = "yes"
    allowed_extensions: list[str] = field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
    )
    min_image_side: int = 32
    near_duplicate_hamming: int = 4
    near_duplicate_min_correlation: float = 0.95


@dataclass
class CropConfig:
    enabled: bool = True
    blur_kernel: int = 5
    threshold: int = 45
    morph_iterations: int = 2
    add_pixels: int = 0
    min_area_ratio: float = 0.2


@dataclass
class PreprocessingConfig:
    image_size: int = 224
    pad_to_square: bool = True
    crop: CropConfig = field(default_factory=CropConfig)


@dataclass
class SplitConfig:
    train: float = 0.70
    val: float = 0.15
    test: float = 0.15


@dataclass
class AugmentationConfig:
    horizontal_flip: bool = True
    rotation_factor: float = 0.04
    translation_factor: float = 0.08
    zoom_factor: float = 0.1
    brightness_factor: float = 0.15
    contrast_factor: float = 0.15


@dataclass
class CNNConfig:
    filters: list[int] = field(default_factory=lambda: [32, 64, 128, 128])
    kernel_size: int = 3
    dense_units: int = 64
    dropout: float = 0.4
    spatial_dropout: float = 0.1
    l2: float = 1e-4


@dataclass
class VGG16Config:
    weights: str | None = "imagenet"
    dropout: float = 0.5
    dense_units: int = 128
    finetune_layers: int = 4


@dataclass
class TrainingConfig:
    batch_size: int = 16
    epochs: int = 40
    learning_rate: float = 1e-3
    optimizer: str = "adam"
    early_stopping_patience: int = 8
    reduce_lr_patience: int = 3
    reduce_lr_factor: float = 0.5
    min_learning_rate: float = 1e-6
    monitor: str = "val_loss"
    use_class_weights: bool = True
    shuffle_buffer: int = 512
    stage1_epochs: int = 25
    stage2_epochs: int = 25
    stage2_learning_rate: float = 1e-5
    threshold_strategy: str = "youden"
    fixed_threshold: float = 0.5
    smoke_epochs: int = 1
    smoke_samples: int = 32


@dataclass
class EvaluationConfig:
    bootstrap_samples: int = 1000
    confidence_level: float = 0.95


@dataclass
class TuningConfig:
    n_trials: int = 8
    search_space: dict[str, list[Any]] = field(
        default_factory=lambda: {
            "learning_rate": [3e-4, 1e-3, 3e-3],
            "batch_size": [8, 16, 32],
            "dropout": [0.3, 0.4, 0.5],
        }
    )


@dataclass
class GradCAMConfig:
    cnn_layer: str | None = None
    vgg16_layer: str | None = "block5_conv3"
    alpha: float = 0.4


@dataclass
class MLflowConfig:
    enabled: bool = True
    experiment_name: str = "brain-tumor-detection"


@dataclass
class AppConfig:
    max_upload_mb: int = 8
    allowed_extensions: list[str] = field(default_factory=lambda: [".jpg", ".jpeg", ".png"])
    max_image_side: int = 8000


@dataclass
class Config:
    """Root configuration object. ``root`` is the project root used to resolve paths."""

    project: ProjectConfig = field(default_factory=ProjectConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    vgg16: VGG16Config = field(default_factory=VGG16Config)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    gradcam: GradCAMConfig = field(default_factory=GradCAMConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
    app: AppConfig = field(default_factory=AppConfig)
    root: Path = field(default_factory=lambda: find_project_root())

    def path(self, name: str) -> Path:
        """Absolute path for an entry of the ``paths`` section."""
        return self.root / getattr(self.paths, name)

    def to_dict(self) -> dict[str, Any]:
        """Serialisable dictionary (the root path is omitted)."""
        out = _to_plain(self)
        out.pop("root", None)
        return out

    @property
    def num_classes(self) -> int:
        return len(self.data.class_names)

    @property
    def positive_label(self) -> int:
        return self.data.class_names.index(self.data.positive_class)


def find_project_root() -> Path:
    """Locate the project root (env override, current directory, then package location)."""
    env_root = os.environ.get(ENV_ROOT)
    if env_root:
        return Path(env_root).resolve()
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "configs" / "config.yaml").is_file():
            return candidate
    return Path(__file__).resolve().parents[2]


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, list | tuple):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    return obj


def _is_dataclass_type(tp: Any) -> bool:
    return isinstance(tp, type) and is_dataclass(tp)


def _build(cls: type, data: dict[str, Any], path: str = "") -> Any:
    """Instantiate dataclass ``cls`` from ``data``; unknown keys raise ``ValueError``."""
    hints = typing.get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown configuration key(s) in '{path or 'root'}': {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        tp = hints[name]
        if _is_dataclass_type(tp):
            if not isinstance(value, dict):
                raise ValueError(f"Configuration section '{path}{name}' must be a mapping.")
            kwargs[name] = _build(tp, value, f"{path}{name}.")
        else:
            kwargs[name] = _coerce(tp, value, f"{path}{name}")
    return cls(**kwargs)


def _coerce(tp: Any, value: Any, name: str) -> Any:
    origin = typing.get_origin(tp)
    if origin in (types.UnionType, typing.Union):
        if value is None and type(None) in typing.get_args(tp):
            return None
        tp = next(a for a in typing.get_args(tp) if a is not type(None))
        origin = typing.get_origin(tp)
    if tp is Path:
        return Path(value)
    try:
        if tp is float:
            return float(value)
        if tp is int and not isinstance(value, bool):
            return int(value)
        if tp is bool:
            if not isinstance(value, bool):
                raise TypeError("expected a boolean")
            return value
        if tp is str:
            return str(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid value for '{name}': {value!r} ({exc})") from exc
    if origin is list and not isinstance(value, list):
        raise ValueError(f"Invalid value for '{name}': expected a list, got {value!r}")
    return value


def _apply_env_overrides(raw: dict[str, Any], environ: dict[str, str]) -> None:
    for key, value in environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        parts = key[len(ENV_PREFIX) :].lower().split("__")
        if len(parts) != 2:
            raise ValueError(f"Environment override '{key}' must look like BTD__SECTION__KEY")
        section, name = parts
        raw.setdefault(section, {})
        if not isinstance(raw[section], dict):
            raise ValueError(f"Environment override '{key}' targets a non-section entry")
        raw[section][name] = yaml.safe_load(value)


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, dict[str, Any]] | None = None,
    environ: dict[str, str] | None = None,
) -> Config:
    """Load configuration from YAML, then apply environment and explicit overrides.

    Args:
        path: YAML file. Defaults to ``$BTD_CONFIG`` or ``<project root>/configs/config.yaml``.
        overrides: ``{section: {key: value}}`` applied last (used by CLIs and tests).
        environ: Environment mapping, defaults to ``os.environ``.
    """
    root = find_project_root()
    config_path = Path(path or os.environ.get(ENV_CONFIG) or root / "configs" / "config.yaml")
    raw: dict[str, Any] = {}
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    elif path is not None:
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file {config_path} must contain a mapping.")

    _apply_env_overrides(raw, dict(os.environ if environ is None else environ))
    for section, values in (overrides or {}).items():
        raw.setdefault(section, {})
        raw[section].update(values)

    config = _build(Config, raw)
    config.root = root
    _validate(config)
    return config


def _validate(config: Config) -> None:
    names = config.data.class_names
    if not all(isinstance(n, str) for n in names) or not isinstance(
        config.data.positive_class, str
    ):
        raise ValueError(
            "data.class_names and data.positive_class must be strings; quote YAML values such as "
            '"no" and "yes" (YAML 1.1 reads bare no/yes as booleans).'
        )
    total = config.split.train + config.split.val + config.split.test
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split fractions must sum to 1.0, got {total}")
    if config.data.positive_class not in config.data.class_names:
        raise ValueError("data.positive_class must be one of data.class_names")
    if config.training.threshold_strategy not in {"youden", "f2", "fixed"}:
        raise ValueError("training.threshold_strategy must be one of: youden, f2, fixed")
    if config.preprocessing.image_size < 32:
        raise ValueError("preprocessing.image_size must be >= 32")
    if config.vgg16.weights not in {None, "imagenet"}:
        raise ValueError("vgg16.weights must be 'imagenet' or null")
