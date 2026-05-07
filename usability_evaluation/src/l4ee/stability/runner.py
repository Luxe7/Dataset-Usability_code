"""Stability and significance stage."""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from typing import Any

from l4ee.core.config import ExperimentConfig
from l4ee.core.logging_utils import get_logger
from l4ee.core.paths import stage_dir
from l4ee.io.files import iter_jsonl, write_csv, write_json
from l4ee.stats.bootstrap import bootstrap_micro_f1, paired_bootstrap_difference, summarize_distribution


JsonDict = dict[str, Any]


def _event_signature(event: JsonDict) -> tuple[str, tuple[tuple[str, str], ...]]:
    args = tuple(sorted((str(argument.get("role", "")), str(argument.get("value", argument.get("text", "")))) for argument in event.get("arguments", []) if isinstance(argument, dict)))
    return str(event.get("event_type", "")), args


def _triplet_signature(doc_row: JsonDict) -> set[tuple[str, str, str]]:
    signatures: set[tuple[str, str, str]] = set()
    for event in doc_row.get("pred_events", []):
        event_type = str(event.get("event_type", ""))
        for argument in event.get("arguments", []):
            if isinstance(argument, dict):
                signatures.add((event_type, str(argument.get("role", "")), str(argument.get("value", argument.get("text", "")))))
    return signatures


def _event_set(doc_row: JsonDict) -> set[tuple[str, tuple[tuple[str, str], ...]]]:
    return {_event_signature(event) for event in doc_row.get("pred_events", [])}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b) if (a or b) else 0.0


def run_stability(config: ExperimentConfig) -> None:
    """Measure repeated-run stability and paired significance."""

    logger = get_logger(config, "stability")
    analysis_level = int(config.stability.get("analysis_level", 0))
    samples = int(config.stability.get("bootstrap_samples", 200))
    summary_rows: list[JsonDict] = []
    jaccard_distribution: list[JsonDict] = []
    significance_tests: list[JsonDict] = []

    for dataset_name, dataset_config in config.dataset_configs.items():
        grouped_runs: defaultdict[tuple[str, str], list[tuple[str, list[JsonDict]]]] = defaultdict(list)
        all_groups: list[tuple[tuple[str, str], str, list[JsonDict]]] = []

        for prediction_source in dataset_config.predictions:
            metrics_path = stage_dir(
                config,
                "evaluated",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
                level=analysis_level,
            ) / "doc_metrics.jsonl"
            if not metrics_path.exists():
                continue
            doc_rows = list(iter_jsonl(metrics_path))
            grouped_runs[(prediction_source.model, prediction_source.method)].append((prediction_source.run_id, doc_rows))
            all_groups.append(((prediction_source.model, prediction_source.method), prediction_source.run_id, doc_rows))

        for (model, method), runs in grouped_runs.items():
            run_metrics: list[float] = []
            event_jaccards: list[float] = []
            triplet_jaccards: list[float] = []
            bootstrap_rows: list[JsonDict] = []

            for run_id, doc_rows in runs:
                metrics_file = stage_dir(
                    config,
                    "evaluated",
                    dataset=dataset_name,
                    model=model,
                    method=method,
                    run_id=run_id,
                ) / ("metrics_raw.json" if analysis_level == 0 else f"metrics_repaired_level_{analysis_level}.json")
                if metrics_file.exists():
                    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
                    run_metrics.append(float(metrics.get("eae_triplet_f1", 0.0)))
                bootstrap_rows.append(
                    {
                        "run_id": run_id,
                        **bootstrap_micro_f1(doc_rows, "eae_triplet_tp", "eae_triplet_fp", "eae_triplet_fn", samples, config.seed),
                    }
                )

            if len(runs) >= 2:
                for (run_a, docs_a), (run_b, docs_b) in itertools.combinations(runs, 2):
                    docs_a_map = {row["doc_id"]: row for row in docs_a}
                    docs_b_map = {row["doc_id"]: row for row in docs_b}
                    common_ids = sorted(set(docs_a_map) & set(docs_b_map))
                    for doc_id in common_ids:
                        event_jaccard = _jaccard(_event_set(docs_a_map[doc_id]), _event_set(docs_b_map[doc_id]))
                        triplet_jaccard = _jaccard(_triplet_signature(docs_a_map[doc_id]), _triplet_signature(docs_b_map[doc_id]))
                        event_jaccards.append(event_jaccard)
                        triplet_jaccards.append(triplet_jaccard)
                        jaccard_distribution.append(
                            {
                                "dataset": dataset_name,
                                "model": model,
                                "method": method,
                                "run_a": run_a,
                                "run_b": run_b,
                                "doc_id": doc_id,
                                "event_jaccard": event_jaccard,
                                "triplet_jaccard": triplet_jaccard,
                            }
                        )

            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "model": model,
                    "method": method,
                    "repair_level": analysis_level,
                    "run_count": len(runs),
                    "eae_triplet_f1_mean": summarize_distribution(run_metrics)["mean"],
                    "eae_triplet_f1_std": summarize_distribution(run_metrics)["std"],
                    "event_jaccard_mean": summarize_distribution(event_jaccards)["mean"],
                    "event_jaccard_std": summarize_distribution(event_jaccards)["std"],
                    "triplet_jaccard_mean": summarize_distribution(triplet_jaccards)["mean"],
                    "triplet_jaccard_std": summarize_distribution(triplet_jaccards)["std"],
                    "bootstrap": bootstrap_rows,
                }
            )

        group_representatives: dict[tuple[str, str], list[JsonDict]] = {
            key: runs[0][1] for key, runs in grouped_runs.items() if runs
        }
        for (model_a, method_a), (model_b, method_b) in itertools.combinations(sorted(group_representatives), 2):
            docs_a_map = {row["doc_id"]: row for row in group_representatives[(model_a, method_a)]}
            docs_b_map = {row["doc_id"]: row for row in group_representatives[(model_b, method_b)]}
            common_ids = sorted(set(docs_a_map) & set(docs_b_map))
            rows_a = [docs_a_map[doc_id] for doc_id in common_ids]
            rows_b = [docs_b_map[doc_id] for doc_id in common_ids]
            significance = paired_bootstrap_difference(rows_a, rows_b, "eae_triplet_tp", "eae_triplet_fp", "eae_triplet_fn", samples, config.seed)
            significance_tests.append(
                {
                    "dataset": dataset_name,
                    "repair_level": analysis_level,
                    "system_a": f"{model_a}/{method_a}",
                    "system_b": f"{model_b}/{method_b}",
                    **significance,
                }
            )

    output_dir = stage_dir(config, "stability")
    write_csv(output_dir / "stability_summary.csv", summary_rows)
    write_json(output_dir / "jaccard_distribution.json", jaccard_distribution)
    write_json(output_dir / "significance_tests.json", significance_tests)
    logger.info("stability groups=%s comparisons=%s", len(summary_rows), len(significance_tests))
