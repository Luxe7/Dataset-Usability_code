"""Filesystem layout helpers."""

from __future__ import annotations

from pathlib import Path

from l4ee.core.config import ExperimentConfig


def safe_component(value: str) -> str:
    """Return a filesystem-safe path component."""

    return value.replace("\\", "_").replace("/", "_").strip()


def experiment_root(config: ExperimentConfig) -> Path:
    """Root output directory for one experiment."""

    return (config.root_dir / config.output_dir / safe_component(config.experiment_name)).resolve()


def ensure_dir(path: Path) -> Path:
    """Create a directory if it does not exist."""

    path.mkdir(parents=True, exist_ok=True)
    return path


def stage_dir(
    config: ExperimentConfig,
    stage: str,
    dataset: str | None = None,
    model: str | None = None,
    method: str | None = None,
    run_id: str | None = None,
    level: int | None = None,
) -> Path:
    """Build a stage directory path."""

    path = experiment_root(config) / safe_component(stage)
    if dataset:
        path /= safe_component(dataset)
    if model:
        path /= safe_component(model)
    if method:
        path /= safe_component(method)
    if run_id:
        path /= safe_component(run_id)
    if level is not None:
        path /= f"level_{level}"
    return ensure_dir(path)


def logs_dir(config: ExperimentConfig) -> Path:
    """Shared logs directory."""

    return ensure_dir(experiment_root(config) / "logs")
