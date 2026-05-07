"""Generate L4EE configs for experiment result folders in this workspace."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
SCHEMA_DIR = ROOT / "schemas"
GENERATED_ROOT = ROOT / "configs" / "generated"
EXPERIMENT_CONFIG_DIR = ROOT / "configs" / "experiments"

EXPERIMENT_DIRS = [
    "e1_0shot_fewshot",
    "e2_schema_e",
    "e3_code4struct",
    "e4_randomshot",
]

BASE_CONFIG = {
    "seed": 42,
    "repair": {
        "enabled": True,
        "levels": [0, 1, 2, 3, 4],
        "dedup_similarity_threshold": 0.8,
    },
    "matching": {
        "eae_mode": "triplet",
        "event_matcher": "greedy",
        "full_event_mode": ["strict", "relaxed"],
    },
    "slices": {
        "length_buckets": [256, 512, 1024],
        "density_buckets": [1, 2, 5],
        "tail_split": [0.2, 0.6, 1.0],
    },
    "stability": {
        "enabled": True,
        "analysis_level": 0,
        "bootstrap_samples": 200,
    },
    "semantic_eval": {
        "enabled": True,
        "use_rule_layer": True,
        "use_llm_judge": False,
    },
    "usability_score": {
        "enabled": True,
        "score_scale": 100.0,
        "unusable_threshold": 60.0,
        "interpolation_points": [[0, 0.0], [1, 0.05], [2, 0.18], [3, 0.45], [4, 0.8]],
    },
    "report": {
        "export_tex": True,
        "export_fig_csv": True,
        "export_error_cases": True,
        "error_cases_top_n": 20,
    },
    "runtime": {
        "severe_fp_event_threshold": 3,
    },
}


def relpath(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def read_gold_doc_ids(dataset_name: str) -> set[str]:
    path = DATASET_DIR / f"{dataset_name}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload if isinstance(payload, list) else payload.get("docs", [])
    return {str(item.get("doc_id")) for item in records if isinstance(item, dict) and item.get("doc_id") is not None}


def strip_txt_suffix(value: str) -> str:
    return value[:-4] if value.endswith(".txt") else value


def adapt_prediction_doc_ids_if_needed(
    config_name: str,
    dataset_name: str,
    prediction_path: Path,
    method: str,
) -> Path:
    gold_ids = read_gold_doc_ids(dataset_name)
    rows = []
    prediction_ids: set[str] = set()
    with prediction_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append(row)
            prediction_ids.add(str(row.get("doc_id", "")))

    if gold_ids & prediction_ids:
        return prediction_path

    stripped_ids = {strip_txt_suffix(item) for item in prediction_ids}
    if not (gold_ids & stripped_ids):
        return prediction_path

    adapted_path = GENERATED_ROOT / config_name / "predictions" / dataset_name / f"{method}_predictions.jsonl"
    adapted_path.parent.mkdir(parents=True, exist_ok=True)
    with adapted_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            old_doc_id = str(row.get("doc_id", ""))
            row["doc_id"] = strip_txt_suffix(old_doc_id)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return adapted_path


def prediction_source(exp_dir: Path, prediction_path: Path) -> dict[str, object]:
    relative_parts = prediction_path.relative_to(exp_dir).parts
    dataset_name = relative_parts[0]
    model = relative_parts[1] if len(relative_parts) > 1 else "unknown_model"
    method = prediction_path.stem.removesuffix("_predictions")
    return {
        "path": relpath(prediction_path),
        "format": "jsonl_embedded",
        "model": model,
        "method": method,
        "run_id": "run_1",
        "generation_meta": {
            "source_experiment_dir": exp_dir.name,
        },
        "dataset": dataset_name,
    }


def build_dataset_config(dataset_name: str, sources: list[dict[str, object]]) -> dict[str, object]:
    clean_sources = []
    for source in sources:
        item = dict(source)
        item.pop("dataset", None)
        clean_sources.append(item)
    return {
        "dataset_name": dataset_name,
        "language": "",
        "schema": {
            "source": "file",
            "path": relpath(SCHEMA_DIR / f"{dataset_name}_schema.json"),
            "format": "schema_json",
        },
        "gold": {
            "source": "file",
            "path": relpath(DATASET_DIR / f"{dataset_name}.json"),
            "format": "gold_json",
        },
        "predictions": clean_sources,
        "alias_rules": {
            "number_normalization": True,
            "whitespace_normalization": True,
            "punctuation_normalization": True,
            "casefold": False,
        },
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    generated = []
    for exp_name in EXPERIMENT_DIRS:
        exp_dir = ROOT / exp_name
        if not exp_dir.exists():
            continue

        grouped: dict[str, list[dict[str, object]]] = {}
        config_name = f"eval_{exp_name}"
        for prediction_path in sorted(exp_dir.rglob("*_predictions.jsonl")):
            relative_parts = prediction_path.relative_to(exp_dir).parts
            dataset_name = relative_parts[0]
            method = prediction_path.stem.removesuffix("_predictions")
            if not (DATASET_DIR / f"{dataset_name}.json").exists():
                continue
            if not (SCHEMA_DIR / f"{dataset_name}_schema.json").exists():
                continue
            prediction_path = adapt_prediction_doc_ids_if_needed(config_name, dataset_name, prediction_path, method)
            source = prediction_source(exp_dir, prediction_path) if prediction_path.is_relative_to(exp_dir) else {
                "path": relpath(prediction_path),
                "format": "jsonl_embedded",
                "model": relative_parts[1] if len(relative_parts) > 1 else "unknown_model",
                "method": method,
                "run_id": "run_1",
                "generation_meta": {
                    "source_experiment_dir": exp_dir.name,
                    "adapted_doc_id": "strip_trailing_txt",
                },
                "dataset": dataset_name,
            }
            grouped.setdefault(dataset_name, []).append(source)

        if not grouped:
            continue

        dataset_config_dir = GENERATED_ROOT / config_name / "datasets"
        for dataset_name, sources in grouped.items():
            write_json(dataset_config_dir / f"{dataset_name}.yaml", build_dataset_config(dataset_name, sources))

        experiment_config = {
            **BASE_CONFIG,
            "experiment_name": config_name,
            "inputs": {
                "output_dir": "outputs",
                "datasets_dir": relpath(dataset_config_dir),
            },
            "datasets": sorted(grouped),
        }
        config_path = EXPERIMENT_CONFIG_DIR / f"{config_name}.yaml"
        write_json(config_path, experiment_config)
        generated.append(
            {
                "experiment": config_name,
                "config": relpath(config_path),
                "datasets": sorted(grouped),
                "prediction_files": sum(len(items) for items in grouped.values()),
            }
        )

    print(json.dumps(generated, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
