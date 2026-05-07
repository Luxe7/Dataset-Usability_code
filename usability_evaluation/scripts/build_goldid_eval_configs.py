"""Build gold-id aligned evaluation configs for Qwen and GPT-5.4-mini results.

The current evaluation runner scores only documents that have a prediction row.
For a fair post-filter evaluation, this script creates derived JSONL prediction
files with exactly one row per current gold document id from dataset_inference.
Rows whose doc_id is not in the current gold set are dropped; missing gold ids
are filled with an empty prediction so they count as false negatives downstream.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
GOLD_DIR = ROOT / "dataset_inference"
SCHEMA_DIR = ROOT / "schemas"
GENERATED_ROOT = ROOT / "configs" / "generated_goldid"
EXPERIMENT_CONFIG_DIR = ROOT / "configs" / "experiments"


BASE_CONFIG: dict[str, Any] = {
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


RUN_GROUPS: dict[str, list[dict[str, str]]] = {
    "goldid_qwen": [
        {
            "method": "e1_zero_shot",
            "model": "qwen3.5-flash",
            "root": "e1_0shot_fewshot",
            "glob": "*/qwen3.5-flash/E1/*/E1_zero_shot_predictions.jsonl",
        },
        {
            "method": "e1_few_shot",
            "model": "qwen3.5-flash",
            "root": "e1_0shot_fewshot",
            "glob": "*/qwen3.5-flash/E1/*/E1_few_shot_predictions.jsonl",
        },
        {
            "method": "e2_schema_e",
            "model": "qwen3.5-flash",
            "root": "e2_schema_e",
            "glob": "*/qwen3.5-flash/E1/*/E1_few_shot_predictions.jsonl",
        },
        {
            "method": "e3_code4struct",
            "model": "qwen3.5-flash",
            "root": "e3_code4struct",
            "glob": "*/qwen3.5-flash/E3/*/E3_code4struct_predictions.jsonl",
        },
        {
            "method": "e4_randomshot",
            "model": "qwen3.5-flash",
            "root": "e4_randomshot",
            "glob": "*/qwen3.5-flash/E1/*/E1_few_shot_predictions.jsonl",
        },
    ],
    "goldid_54mini": [
        {
            "method": "e1_zero_shot",
            "model": "gpt-5.4-mini",
            "root": "results_5.4mini_by_experiment/e1_zero_shot",
            "glob": "*/gpt-5.4-mini/E1/*/E1_zero_shot_predictions.jsonl",
        },
        {
            "method": "e1_few_shot",
            "model": "gpt-5.4-mini",
            "root": "results_5.4mini_by_experiment/e1_few_shot",
            "glob": "*/gpt-5.4-mini/E1/*/E1_few_shot_predictions.jsonl",
        },
        {
            "method": "e2_schema_e",
            "model": "gpt-5.4-mini",
            "root": "results_5.4mini_by_experiment/e2_schema_e",
            "glob": "*/gpt-5.4-mini/E1/*/E1_few_shot_predictions.jsonl",
        },
        {
            "method": "e3_code4struct",
            "model": "gpt-5.4-mini",
            "root": "results_5.4mini_by_experiment/e3_code4struct",
            "glob": "*/gpt-5.4-mini/E3/*/E3_code4struct_predictions.jsonl",
        },
        {
            "method": "e4_randomshot",
            "model": "gpt-5.4-mini",
            "root": "results_5.4mini_by_experiment/e4_randomshot",
            "glob": "*/gpt-5.4-mini/E1/*/E1_few_shot_predictions.jsonl",
        },
    ],
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def relpath(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def dataset_name_from_prediction(path: Path, source_root: Path) -> str:
    return path.relative_to(source_root).parts[0]


def read_gold(dataset_name: str) -> list[dict[str, Any]]:
    payload = read_json(GOLD_DIR / f"{dataset_name}.json")
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and isinstance(payload.get("docs"), list):
        records = payload["docs"]
    else:
        raise ValueError(f"Unsupported gold payload: {dataset_name}")
    return [item for item in records if isinstance(item, dict) and item.get("doc_id") is not None]


def doc_id_variants(doc_id: str) -> list[str]:
    variants = [doc_id]
    if doc_id.endswith(".txt"):
        variants.append(doc_id[:-4])
    else:
        variants.append(f"{doc_id}.txt")
    return variants


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["_source_line_no"] = line_no
            rows.append(row)
    return rows


def empty_prediction_row(dataset_name: str, gold_doc: dict[str, Any]) -> dict[str, Any]:
    doc_id = str(gold_doc["doc_id"])
    return {
        "dataset": dataset_name,
        "doc_id": doc_id,
        "text": str(gold_doc.get("text") or ""),
        "prompt": "",
        "prediction": json.dumps({"id": doc_id, "events": []}, ensure_ascii=False),
        "reference": gold_doc.get("events", []),
        "meta": {"goldid_synthetic_empty_prediction": True},
    }


def align_prediction_file(
    *,
    group_name: str,
    method: str,
    model: str,
    dataset_name: str,
    source_path: Path,
) -> tuple[Path, dict[str, Any]]:
    gold_docs = read_gold(dataset_name)
    gold_ids = [str(item["doc_id"]) for item in gold_docs]
    gold_id_set = set(gold_ids)
    gold_by_id = {str(item["doc_id"]): item for item in gold_docs}

    rows = iter_jsonl(source_path)
    rows_by_doc_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    adapted_doc_ids = 0
    dropped_not_in_gold = 0

    for row in rows:
        raw_doc_id = str(row.get("doc_id", ""))
        matched_doc_id = None
        for candidate in doc_id_variants(raw_doc_id):
            if candidate in gold_id_set:
                matched_doc_id = candidate
                break
        if matched_doc_id is None:
            dropped_not_in_gold += 1
            continue
        if matched_doc_id != raw_doc_id:
            row["doc_id"] = matched_doc_id
            adapted_doc_ids += 1
        rows_by_doc_id[matched_doc_id].append(row)

    aligned_rows: list[dict[str, Any]] = []
    duplicate_rows_dropped = 0
    missing_gold_ids: list[str] = []
    for doc_id in gold_ids:
        candidates = rows_by_doc_id.get(doc_id, [])
        if candidates:
            aligned_rows.append(candidates[0])
            duplicate_rows_dropped += max(0, len(candidates) - 1)
        else:
            missing_gold_ids.append(doc_id)
            aligned_rows.append(empty_prediction_row(dataset_name, gold_by_id[doc_id]))

    out_path = GENERATED_ROOT / group_name / "predictions" / method / dataset_name / source_path.name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in aligned_rows:
            row.pop("_source_line_no", None)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "group": group_name,
        "method": method,
        "model": model,
        "dataset": dataset_name,
        "source_path": relpath(source_path),
        "aligned_path": relpath(out_path),
        "gold_docs": len(gold_ids),
        "source_rows": len(rows),
        "aligned_rows": len(aligned_rows),
        "dropped_not_in_gold": dropped_not_in_gold,
        "missing_gold_predictions": len(missing_gold_ids),
        "duplicate_prediction_rows_dropped": duplicate_rows_dropped,
        "adapted_doc_ids": adapted_doc_ids,
        "missing_gold_id_examples": missing_gold_ids[:10],
    }
    return out_path, manifest


def build_dataset_config(dataset_name: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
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
            "path": relpath(GOLD_DIR / f"{dataset_name}.json"),
            "format": "gold_json",
        },
        "predictions": sources,
        "alias_rules": {
            "number_normalization": True,
            "whitespace_normalization": True,
            "punctuation_normalization": True,
            "casefold": False,
        },
    }


def build_group(group_name: str) -> dict[str, Any]:
    grouped_sources: dict[str, list[dict[str, Any]]] = defaultdict(list)
    manifests: list[dict[str, Any]] = []

    for source in RUN_GROUPS[group_name]:
        source_root = ROOT / source["root"]
        if not source_root.exists():
            continue
        for prediction_path in sorted(source_root.glob(source["glob"])):
            dataset_name = dataset_name_from_prediction(prediction_path, source_root)
            if not (GOLD_DIR / f"{dataset_name}.json").exists():
                continue
            if not (SCHEMA_DIR / f"{dataset_name}_schema.json").exists():
                continue
            aligned_path, manifest = align_prediction_file(
                group_name=group_name,
                method=source["method"],
                model=source["model"],
                dataset_name=dataset_name,
                source_path=prediction_path,
            )
            manifests.append(manifest)
            grouped_sources[dataset_name].append(
                {
                    "path": relpath(aligned_path),
                    "format": "jsonl_embedded",
                    "model": source["model"],
                    "method": source["method"],
                    "run_id": "run_1",
                    "generation_meta": {
                        "source_group": group_name,
                        "source_experiment_dir": source["root"],
                        "source_prediction": relpath(prediction_path),
                        "goldid_aligned": True,
                    },
                }
            )

    if not grouped_sources:
        raise RuntimeError(f"No prediction sources found for {group_name}")

    dataset_config_dir = GENERATED_ROOT / group_name / "datasets"
    for dataset_name, sources in sorted(grouped_sources.items()):
        sources.sort(key=lambda item: str(item["method"]))
        write_json(dataset_config_dir / f"{dataset_name}.yaml", build_dataset_config(dataset_name, sources))

    experiment_config = {
        **BASE_CONFIG,
        "experiment_name": group_name,
        "inputs": {
            "output_dir": "outputs_goldid",
            "datasets_dir": relpath(dataset_config_dir),
        },
        "datasets": sorted(grouped_sources),
    }
    config_path = EXPERIMENT_CONFIG_DIR / f"{group_name}.yaml"
    write_json(config_path, experiment_config)
    write_json(GENERATED_ROOT / group_name / "filter_manifest.json", manifests)

    return {
        "experiment": group_name,
        "config": relpath(config_path),
        "datasets": sorted(grouped_sources),
        "prediction_sources": sum(len(items) for items in grouped_sources.values()),
        "filter_manifest": relpath(GENERATED_ROOT / group_name / "filter_manifest.json"),
        "total_dropped_not_in_gold": sum(int(item["dropped_not_in_gold"]) for item in manifests),
        "total_missing_gold_predictions": sum(int(item["missing_gold_predictions"]) for item in manifests),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--group",
        choices=sorted(RUN_GROUPS),
        action="append",
        help="Build only selected group(s). Defaults to all.",
    )
    args = parser.parse_args()

    groups = args.group or sorted(RUN_GROUPS)
    summaries = [build_group(group_name) for group_name in groups]
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
