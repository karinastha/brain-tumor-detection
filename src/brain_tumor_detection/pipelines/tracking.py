"""Thin, fail-soft MLflow wrapper: tracking problems never abort a training run."""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from brain_tumor_detection.config import Config
from brain_tumor_detection.logger import get_logger

logger = get_logger(__name__)


def flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dictionaries into ``a.b.c`` keys with string-safe values."""
    out: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


class Tracker(AbstractContextManager):
    """Context manager around an MLflow run. No-op when disabled or when MLflow fails."""

    def __init__(
        self, cfg: Config, run_name: str, enabled: bool | None = None, nested: bool = False
    ):
        self.cfg = cfg
        self.run_name = run_name
        self.enabled = cfg.mlflow.enabled if enabled is None else enabled
        self.nested = nested
        self._mlflow = None
        self._active = False

    def __enter__(self) -> Tracker:
        if not self.enabled:
            return self
        try:
            import mlflow

            base = self.cfg.path("mlruns_dir")
            base.mkdir(parents=True, exist_ok=True)
            mlflow.set_tracking_uri(f"sqlite:///{(base / 'mlflow.db').as_posix()}")
            name = self.cfg.mlflow.experiment_name
            if mlflow.get_experiment_by_name(name) is None:
                mlflow.create_experiment(
                    name, artifact_location=(base / "artifacts").resolve().as_uri()
                )
            mlflow.set_experiment(name)
            mlflow.start_run(run_name=self.run_name, nested=self.nested)
            self._mlflow, self._active = mlflow, True
        except Exception as exc:  # noqa: BLE001 - tracking must never break training
            logger.warning("MLflow disabled for this run: %s", exc)
            self.enabled = False
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._active:
            try:
                self._mlflow.end_run(status="FAILED" if exc_type else "FINISHED")
            except Exception as err:  # noqa: BLE001
                logger.warning("MLflow end_run failed: %s", err)
        return None

    def _safe(self, func_name: str, *args, **kwargs) -> None:
        if not self._active:
            return
        try:
            getattr(self._mlflow, func_name)(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("MLflow call failed: %s", exc)

    def log_params(self, params: dict[str, Any]) -> None:
        clean = {k: ("" if v is None else str(v))[:500] for k, v in flatten(params).items()}
        # MLflow limits 100 params per batch.
        items = list(clean.items())
        for i in range(0, len(items), 90):
            self._safe("log_params", dict(items[i : i + 90]))

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        numeric = {k: float(v) for k, v in metrics.items() if isinstance(v, int | float) and v == v}
        self._safe("log_metrics", numeric, step=step)

    def set_tags(self, tags: dict[str, Any]) -> None:
        self._safe("set_tags", {k: str(v) for k, v in tags.items()})

    def log_artifacts(self, path: str | Path, artifact_path: str | None = None) -> None:
        self._safe("log_artifacts", str(path), artifact_path)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        self._safe("log_artifact", str(path), artifact_path)
