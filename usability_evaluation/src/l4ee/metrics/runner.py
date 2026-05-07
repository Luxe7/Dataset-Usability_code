"""Metrics stage."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from l4ee.core.config import ExperimentConfig
from l4ee.core.logging_utils import get_logger
from l4ee.core.models import DatasetSchema
from l4ee.core.paths import stage_dir
from l4ee.io.files import iter_jsonl, write_csv, write_json, write_jsonl
from l4ee.issues.registry import collect_content_issue_counts, merge_issue_counts, sorted_counter
from l4ee.match.runner import compute_doc_match
from l4ee.stats.bootstrap import precision_recall_f1, summarize_distribution
from l4ee.usability.scoring import ErrorDrivenUsabilityScorer


JsonDict = dict[str, Any]


def _load_schema(config: ExperimentConfig, dataset_name: str) -> DatasetSchema:
    payload = json.loads((stage_dir(config, "normalized", dataset=dataset_name) / "schema.json").read_text(encoding="utf-8"))
    return DatasetSchema.from_payload(payload, dataset_name)


def _load_gold_map(config: ExperimentConfig, dataset_name: str) -> dict[str, JsonDict]:
    gold_path = stage_dir(config, "normalized", dataset=dataset_name) / "normalized_gold.jsonl"
    return {row["doc_id"]: row for row in iter_jsonl(gold_path)}


def _aggregate_metrics(
    dataset_name: str,
    prediction_source,
    level: int,
    doc_rows: list[JsonDict],
    validation_summary: JsonDict,
    repair_cost_avg: float,
    dedup_summary: JsonDict,
    severe_threshold: int,
) -> JsonDict:
    counts: Counter[str] = Counter()
    pred_events = [int(row.get("pred_event_count", 0)) for row in doc_rows]
    pred_args = [int(row.get("pred_arg_count", 0)) for row in doc_rows]
    engineering_scores = [float(row.get("engineering_usability_score", 100.0)) for row in doc_rows]
    engineering_penalties = [float(row.get("engineering_usability_penalty", 0.0)) for row in doc_rows]
    issue_counter: Counter[str] = Counter()
    severe_count = 0

    for row in doc_rows:
        for key in (
            "ed_set_tp",
            "ed_set_fp",
            "ed_set_fn",
            "ed_multiset_tp",
            "ed_multiset_fp",
            "ed_multiset_fn",
            "eae_triplet_tp",
            "eae_triplet_fp",
            "eae_triplet_fn",
            "eae_eventmatched_tp",
            "eae_eventmatched_fp",
            "eae_eventmatched_fn",
            "full_strict_tp",
            "full_strict_fp",
            "full_strict_fn",
            "full_relaxed_tp",
            "full_relaxed_fp",
            "full_relaxed_fn",
        ):
            counts[key] += int(row.get(key, 0))
        issue_counter.update(Counter(row.get("all_issue_code_counts", {})))
        severe = (not row.get("parse_ok", True)) or (level >= 2 and not row.get("repair_schema_ok", True)) or (len(row.get("unmatched_pred_indices", [])) > severe_threshold)
        severe_count += int(severe)
        row["severe_error"] = severe

    metrics = {
        "dataset": dataset_name,
        "model": prediction_source.model,
        "method": prediction_source.method,
        "run_id": prediction_source.run_id,
        "repair_level": level,
        "docs": len(doc_rows),
        "parse_ok_rate": validation_summary.get("parse_ok_rate", 0.0),
        "schema_ok_rate": validation_summary.get("schema_ok_rate", 0.0) if level == 0 else sum(int(row.get("repair_schema_ok", False)) for row in doc_rows) / len(doc_rows) if doc_rows else 0.0,
        "avg_errors_per_doc": validation_summary.get("avg_errors_per_doc", 0.0),
        "truncation_rate": validation_summary.get("truncation_rate", 0.0),
        "duplicate_event_ratio": dedup_summary.get("duplicate_event_ratio", 0.0) if level >= 4 else 0.0,
        "duplicate_argument_ratio": dedup_summary.get("duplicate_argument_ratio", 0.0) if level >= 4 else 0.0,
        "pred_events_per_doc_mean": summarize_distribution(pred_events)["mean"],
        "pred_events_per_doc_median": summarize_distribution(pred_events)["median"],
        "pred_events_per_doc_p90": summarize_distribution(pred_events)["p90"],
        "pred_args_per_doc_mean": summarize_distribution(pred_args)["mean"],
        "pred_args_per_doc_median": summarize_distribution(pred_args)["median"],
        "pred_args_per_doc_p90": summarize_distribution(pred_args)["p90"],
        "fp_events_per_doc": sum(len(row.get("unmatched_pred_indices", [])) for row in doc_rows) / len(doc_rows) if doc_rows else 0.0,
        "fp_args_per_doc": counts["eae_eventmatched_fp"] / len(doc_rows) if doc_rows else 0.0,
        "repair_cost_avg": repair_cost_avg,
        "severe_error_rate": severe_count / len(doc_rows) if doc_rows else 0.0,
        "engineering_usability_score_mean": summarize_distribution(engineering_scores)["mean"],
        "engineering_usability_score_median": summarize_distribution(engineering_scores)["median"],
        "engineering_usability_score_p90": summarize_distribution(engineering_scores)["p90"],
        "engineering_usability_penalty_mean": summarize_distribution(engineering_penalties)["mean"],
        "engineering_unusable_rate": sum(int(row.get("engineering_usability_unusable", False)) for row in doc_rows) / len(doc_rows) if doc_rows else 0.0,
        "issue_code_frequency": sorted_counter(issue_counter),
    }

    for prefix in ("ed_set", "ed_multiset", "eae_triplet", "eae_eventmatched", "full_strict", "full_relaxed"):
        prf = precision_recall_f1(counts[f"{prefix}_tp"], counts[f"{prefix}_fp"], counts[f"{prefix}_fn"])
        metrics[f"{prefix}_precision"] = prf["precision"]
        metrics[f"{prefix}_recall"] = prf["recall"]
        metrics[f"{prefix}_f1"] = prf["f1"]
    return metrics


def run_evaluate(config: ExperimentConfig) -> None:
    """Evaluate raw and repaired predictions against normalized gold."""

    logger = get_logger(config, "evaluate")
    severe_threshold = int(config.runtime.get("severe_fp_event_threshold", 3))
    levels = sorted(set(int(level) for level in config.repair.get("levels", [0, 1, 2, 3, 4])))
    usability_scorer = ErrorDrivenUsabilityScorer.from_config(config.usability_score)

    for dataset_name, dataset_config in config.dataset_configs.items():
        schema = _load_schema(config, dataset_name)
        gold_map = _load_gold_map(config, dataset_name)

        for prediction_source in dataset_config.predictions:
            validation_summary_path = stage_dir(
                config,
                "validated",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            ) / "validation_summary.json"
            validation_summary = json.loads(validation_summary_path.read_text(encoding="utf-8"))
            dedup_summary_path = stage_dir(
                config,
                "dedup",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            ) / "dedup_summary.json"
            dedup_summary = json.loads(dedup_summary_path.read_text(encoding="utf-8")) if dedup_summary_path.exists() else {}
            repair_summary_path = stage_dir(
                config,
                "repaired",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            ) / "repair_summary.json"
            repair_summary_list = json.loads(repair_summary_path.read_text(encoding="utf-8")) if repair_summary_path.exists() else []
            repair_costs = {int(item["repair_level"]): float(item["repair_cost_avg"]) for item in repair_summary_list}

            metrics_by_level: dict[int, JsonDict] = {}
            csv_rows: list[JsonDict] = []
            for level in levels:
                repaired_path = stage_dir(
                    config,
                    "repaired",
                    dataset=dataset_name,
                    model=prediction_source.model,
                    method=prediction_source.method,
                    run_id=prediction_source.run_id,
                ) / f"repaired_level_{level}.jsonl"
                repaired_rows = list(iter_jsonl(repaired_path))

                doc_rows: list[JsonDict] = []
                event_pairs: list[JsonDict] = []
                for row in repaired_rows:
                    gold_doc = gold_map.get(row["doc_id"])
                    if gold_doc is None:
                        continue
                    pred_events = ((row.get("repaired_output") or {}) if isinstance(row.get("repaired_output"), dict) else {}).get("events", []) or []
                    doc_match = compute_doc_match(gold_doc, pred_events, schema)
                    base_issue_counts = Counter(row.get("error_code_counts", {})) if level == 0 else Counter(row.get("repair_error_code_counts", row.get("error_code_counts", {})))
                    content_issue_counts = collect_content_issue_counts(doc_match, schema)
                    all_issue_counts = merge_issue_counts(base_issue_counts, content_issue_counts)
                    usability = usability_scorer.score_issue_counts(all_issue_counts)
                    doc_match.update(
                        {
                            "dataset": dataset_name,
                            "model": prediction_source.model,
                            "method": prediction_source.method,
                            "run_id": prediction_source.run_id,
                            "repair_level": level,
                            "parse_ok": row.get("parse_ok", False),
                            "schema_ok": row.get("schema_ok", False),
                            "repair_schema_ok": row.get("repair_schema_ok", False),
                            "truncated": row.get("truncated", False),
                            "repair_actions_count": row.get("repair_actions_count", 0),
                            "duplicate_event_count": row.get("duplicate_event_count", 0),
                            "duplicate_argument_count": row.get("duplicate_argument_count", 0),
                            "pred_raw": row.get("raw_output", ""),
                            "pred_repaired": row.get("repaired_output", {}),
                            "structure_issue_codes": row.get("structure_issue_codes", []) if level == 0 else row.get("repair_structure_issue_codes", row.get("structure_issue_codes", [])),
                            "structure_issue_counts": row.get("structure_issue_counts", {}) if level == 0 else row.get("repair_structure_issue_counts", row.get("structure_issue_counts", {})),
                            "self_issue_codes": row.get("self_issue_codes", []) if level == 0 else row.get("repair_self_issue_codes", row.get("self_issue_codes", [])),
                            "self_issue_counts": row.get("self_issue_counts", {}) if level == 0 else row.get("repair_self_issue_counts", row.get("self_issue_counts", {})),
                            "content_issue_codes": sorted(content_issue_counts),
                            "content_issue_counts": sorted_counter(content_issue_counts),
                            "all_issue_codes": sorted(all_issue_counts),
                            "all_issue_code_counts": sorted_counter(all_issue_counts),
                            "active_error_codes": sorted(all_issue_counts),
                            **usability,
                        }
                    )
                    doc_rows.append(doc_match)
                    for pair in doc_match["event_pairs"]:
                        event_pairs.append(
                            {
                                "dataset": dataset_name,
                                "model": prediction_source.model,
                                "method": prediction_source.method,
                                "run_id": prediction_source.run_id,
                                "repair_level": level,
                                "doc_id": row["doc_id"],
                                **pair,
                            }
                        )

                metrics = _aggregate_metrics(
                    dataset_name,
                    prediction_source,
                    level,
                    doc_rows,
                    validation_summary,
                    repair_costs.get(level, 0.0),
                    dedup_summary,
                    severe_threshold,
                )
                metrics_by_level[level] = metrics
                csv_rows.append(metrics)

                output_dir = stage_dir(
                    config,
                    "evaluated",
                    dataset=dataset_name,
                    model=prediction_source.model,
                    method=prediction_source.method,
                    run_id=prediction_source.run_id,
                    level=level,
                )
                write_jsonl(output_dir / "doc_metrics.jsonl", doc_rows)
                write_jsonl(output_dir / "matching_results.jsonl", doc_rows)
                write_jsonl(output_dir / "event_pairs.jsonl", event_pairs)
                issue_counter: Counter[str] = Counter()
                docs_with_issue: Counter[str] = Counter()
                for doc_row in doc_rows:
                    doc_issue_counts = Counter(doc_row.get("all_issue_code_counts", {}))
                    issue_counter.update(doc_issue_counts)
                    for issue_code in doc_issue_counts:
                        docs_with_issue[issue_code] += 1
                issue_rows = [
                    {
                        "dataset": dataset_name,
                        "model": prediction_source.model,
                        "method": prediction_source.method,
                        "run_id": prediction_source.run_id,
                        "repair_level": level,
                        "issue_code": issue_code,
                        "count": int(issue_counter[issue_code]),
                        "docs_with_issue": int(docs_with_issue[issue_code]),
                        "doc_rate": (docs_with_issue[issue_code] / len(doc_rows)) if doc_rows else 0.0,
                        "mean_count_per_doc": (issue_counter[issue_code] / len(doc_rows)) if doc_rows else 0.0,
                    }
                    for issue_code in sorted(issue_counter)
                ]
                write_csv(output_dir / "issue_code_summary.csv", issue_rows)

            raw_level = min(levels) if levels else 0
            raw_metrics = metrics_by_level.get(raw_level, {})
            for level, metrics in metrics_by_level.items():
                metrics["repair_gain"] = {
                    "schema_ok_rate": metrics.get("schema_ok_rate", 0.0) - raw_metrics.get("schema_ok_rate", 0.0),
                    "eae_triplet_f1": metrics.get("eae_triplet_f1", 0.0) - raw_metrics.get("eae_triplet_f1", 0.0),
                    "full_relaxed_f1": metrics.get("full_relaxed_f1", 0.0) - raw_metrics.get("full_relaxed_f1", 0.0),
                }
                run_out = stage_dir(
                    config,
                    "evaluated",
                    dataset=dataset_name,
                    model=prediction_source.model,
                    method=prediction_source.method,
                    run_id=prediction_source.run_id,
                )
                filename = "metrics_raw.json" if level == raw_level else f"metrics_repaired_level_{level}.json"
                write_json(run_out / filename, metrics)
                logger.info(
                    "evaluated dataset=%s model=%s method=%s run_id=%s level=%s eae_triplet_f1=%.4f",
                    dataset_name,
                    prediction_source.model,
                    prediction_source.method,
                    prediction_source.run_id,
                    level,
                    metrics.get("eae_triplet_f1", 0.0),
                )

            run_out = stage_dir(
                config,
                "evaluated",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            )
            write_csv(run_out / "metrics_by_dataset_model.csv", csv_rows)
