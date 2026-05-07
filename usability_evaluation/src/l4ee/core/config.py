"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from l4ee.io.files import load_structured_file


JsonDict = dict[str, Any]


@dataclass(slots=True)
class SourceConfig:
    """A generic data source description."""

    source: str
    path: str | None = None
    format: str | None = None

    @classmethod
    def from_dict(cls, payload: JsonDict | None) -> "SourceConfig":
        payload = payload or {}
        return cls(
            source=str(payload.get("source", "file")),
            path=payload.get("path"),
            format=payload.get("format"),
        )


@dataclass(slots=True)
class PredictionSourceConfig:
    """Prediction file descriptor."""

    path: str
    format: str
    model: str
    method: str
    run_id: str
    generation_meta: JsonDict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: JsonDict) -> "PredictionSourceConfig":
        return cls(
            path=str(payload["path"]),
            format=str(payload.get("format", "jsonl_embedded")),
            model=str(payload.get("model", "unknown_model")),
            method=str(payload.get("method", "unknown_method")),
            run_id=str(payload.get("run_id", "run_1")),
            generation_meta=dict(payload.get("generation_meta") or {}),
        )


@dataclass(slots=True)
class DatasetConfig:
    """Dataset-specific adapter configuration."""

    dataset_name: str
    language: str = ""
    schema: SourceConfig = field(default_factory=lambda: SourceConfig(source="file"))
    gold: SourceConfig = field(default_factory=lambda: SourceConfig(source="file"))
    predictions: list[PredictionSourceConfig] = field(default_factory=list)
    canonical_event_type_map: JsonDict = field(default_factory=dict)
    canonical_role_map: JsonDict = field(default_factory=dict)
    alias_rules: JsonDict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: JsonDict) -> "DatasetConfig":
        return cls(
            dataset_name=str(payload["dataset_name"]),
            language=str(payload.get("language", "")),
            schema=SourceConfig.from_dict(payload.get("schema")),
            gold=SourceConfig.from_dict(payload.get("gold")),
            predictions=[
                PredictionSourceConfig.from_dict(item)
                for item in payload.get("predictions", []) or []
            ],
            canonical_event_type_map=dict(payload.get("canonical_event_type_map") or {}),
            canonical_role_map=dict(payload.get("canonical_role_map") or {}),
            alias_rules=dict(payload.get("alias_rules") or {}),
        )


@dataclass(slots=True)
class ExperimentConfig:
    """Experiment-level runtime configuration."""

    experiment_name: str
    config_path: Path
    root_dir: Path
    output_dir: str = "outputs"
    datasets_dir: str = "configs/datasets"
    dataset_names: list[str] = field(default_factory=list)
    seed: int = 42
    repair: JsonDict = field(default_factory=dict)
    matching: JsonDict = field(default_factory=dict)
    slices: JsonDict = field(default_factory=dict)
    stability: JsonDict = field(default_factory=dict)
    semantic_eval: JsonDict = field(default_factory=dict)
    usability_score: JsonDict = field(default_factory=dict)
    report: JsonDict = field(default_factory=dict)
    runtime: JsonDict = field(default_factory=dict)
    dataset_configs: dict[str, DatasetConfig] = field(default_factory=dict)

    def resolve_path(self, path_value: str | None) -> Path | None:
        if path_value is None:
            return None
        path = Path(path_value)
        if path.is_absolute():
            return path
        return (self.root_dir / path).resolve()


def _derive_project_root(config_path: Path) -> Path:
    if config_path.parent.name == "experiments" and config_path.parent.parent.name == "configs":
        return config_path.parent.parent.parent.resolve()
    return config_path.parent.resolve()


def load_dataset_config(path: Path) -> DatasetConfig:
    payload = load_structured_file(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Dataset config must be an object: {path}")
    return DatasetConfig.from_dict(payload)


def load_experiment_config(config_path: str | Path) -> ExperimentConfig:
    """Load experiment config and linked dataset configs."""

    config_file = Path(config_path).resolve()
    payload = load_structured_file(config_file)
    if not isinstance(payload, dict):
        raise ValueError(f"Experiment config must be an object: {config_file}")

    root_dir = _derive_project_root(config_file)
    dataset_names = [str(item) for item in payload.get("datasets", []) or []]
    config = ExperimentConfig(
        experiment_name=str(payload.get("experiment_name", "default_experiment")),
        config_path=config_file,
        root_dir=root_dir,
        output_dir=str(payload.get("inputs", {}).get("output_dir", payload.get("output_dir", "outputs"))),
        datasets_dir=str(payload.get("inputs", {}).get("datasets_dir", payload.get("datasets_dir", "configs/datasets"))),
        dataset_names=dataset_names,
        seed=int(payload.get("seed", 42)),
        repair=dict(payload.get("repair") or {}),
        matching=dict(payload.get("matching") or {}),
        slices=dict(payload.get("slices") or {}),
        stability=dict(payload.get("stability") or {}),
        semantic_eval=dict(payload.get("semantic_eval") or {}),
        usability_score=dict(payload.get("usability_score") or {}),
        report=dict(payload.get("report") or {}),
        runtime=dict(payload.get("runtime") or {}),
    )

    dataset_configs: dict[str, DatasetConfig] = {}
    for dataset_name in dataset_names:
        dataset_path = config.resolve_path(f"{config.datasets_dir}/{dataset_name}.yaml")
        if dataset_path is None or not dataset_path.exists():
            raise FileNotFoundError(f"Dataset config not found for {dataset_name}: {dataset_path}")
        dataset_configs[dataset_name] = load_dataset_config(dataset_path)

    config.dataset_configs = dataset_configs
    return config
