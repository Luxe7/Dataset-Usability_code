"""Error taxonomy stage."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

from l4ee.core.config import ExperimentConfig
from l4ee.core.logging_utils import get_logger
from l4ee.core.models import DatasetSchema
from l4ee.core.paths import stage_dir
from l4ee.io.files import iter_jsonl, write_csv, write_json, write_jsonl
from l4ee.match.runner import argument_counter


JsonDict = dict[str, Any]


def _load_schema(config: ExperimentConfig, dataset_name: str) -> DatasetSchema:
    payload = json.loads((stage_dir(config, "normalized", dataset=dataset_name) / "schema.json").read_text(encoding="utf-8"))
    return DatasetSchema.from_payload(payload, dataset_name)


def _span_invalid(span: JsonDict, text: str) -> bool:
    start = span.get("start")
    end = span.get("end")
    if start is None or end is None:
        return False
    if start < 0 or end > len(text) or start >= end:
        return True
    span_text = span.get("text")
    if span_text is None:
        return False
    return text[start:end] != span_text


def _find_type_confusions(doc_row: JsonDict, schema: DatasetSchema) -> list[tuple[str, str]]:
    gold_events = doc_row.get("gold_events", [])
    pred_events = doc_row.get("pred_events", [])
    unmatched_gold = doc_row.get("unmatched_gold_indices", [])
    unmatched_pred = doc_row.get("unmatched_pred_indices", [])
    confusions: list[tuple[str, str]] = []
    for gold_index in unmatched_gold:
        gold_event = gold_events[gold_index]
        gold_counter = argument_counter(gold_event, schema)
        best_overlap = 0
        best_type = None
        for pred_index in unmatched_pred:
            pred_event = pred_events[pred_index]
            overlap = sum((gold_counter & argument_counter(pred_event, schema)).values())
            if overlap > best_overlap and gold_event.get("event_type") != pred_event.get("event_type"):
                best_overlap = overlap
                best_type = pred_event.get("event_type", "")
        if best_overlap > 0 and best_type is not None:
            confusions.append((gold_event.get("event_type", ""), best_type))
    return confusions


def assign_error_tags(doc_row: JsonDict, schema: DatasetSchema) -> list[str]:
    """Assign deterministic taxonomy tags to one evaluated document."""

    tags: set[str] = set()
    if not doc_row.get("parse_ok", True):
        tags.add("parse failure")
    if not doc_row.get("schema_ok", True):
        tags.add("schema violation")
    if doc_row.get("truncated", False):
        tags.add("truncation")
    if not doc_row.get("pred_events"):
        if doc_row.get("gold_events"):
            tags.add("missing event")
    if doc_row.get("unmatched_pred_indices"):
        tags.add("hallucinated event")
    if doc_row.get("unmatched_gold_indices"):
        tags.add("missing event")
    if doc_row.get("duplicate_event_count", 0):
        tags.add("duplicate event")
    if doc_row.get("missing_args"):
        tags.add("missing argument")
    if doc_row.get("spurious_args"):
        tags.add("spurious argument")
    if doc_row.get("role_confusions"):
        tags.add("role confusion")
    if doc_row.get("value_mismatches"):
        tags.add("value mismatch")
    if doc_row.get("repair_actions_count", 0) > 0:
        tags.add("fixable by repair")

    text = str(doc_row.get("text", ""))
    for event in doc_row.get("pred_events", []):
        trigger = event.get("trigger", {})
        if isinstance(trigger, dict) and _span_invalid(trigger, text):
            tags.add("boundary overflow")
        for argument in event.get("arguments", []):
            if isinstance(argument, dict) and _span_invalid(argument, text):
                tags.add("boundary overflow")

    for gold_type, pred_type in _find_type_confusions(doc_row, schema):
        if gold_type != pred_type:
            tags.add("event type confusion")
            break
    return sorted(tags)


def run_taxonomy(config: ExperimentConfig) -> None:
    """Build error taxonomy tables and bad-case exports."""

    logger = get_logger(config, "taxonomy")
    levels = sorted(set(int(level) for level in config.repair.get("levels", [0, 1, 2, 3, 4])))
    top_n = int(config.report.get("error_cases_top_n", 20))

    for dataset_name, dataset_config in config.dataset_configs.items():
        schema = _load_schema(config, dataset_name)
        for prediction_source in dataset_config.predictions:
            for level in levels:
                metrics_path = stage_dir(
                    config,
                    "evaluated",
                    dataset=dataset_name,
                    model=prediction_source.model,
                    method=prediction_source.method,
                    run_id=prediction_source.run_id,
                    level=level,
                ) / "doc_metrics.jsonl"
                if not metrics_path.exists():
                    continue
                doc_rows = list(iter_jsonl(metrics_path))

                tag_counter: Counter[str] = Counter()
                confusion_counter: Counter[tuple[str, str]] = Counter()
                role_breakdown: defaultdict[tuple[str, str], Counter[str]] = defaultdict(Counter)
                error_cases: list[JsonDict] = []

                for doc_row in doc_rows:
                    tags = assign_error_tags(doc_row, schema)
                    doc_row["error_tags"] = tags
                    tag_counter.update(tags)
                    for gold_type, pred_type in _find_type_confusions(doc_row, schema):
                        confusion_counter[(gold_type, pred_type)] += 1

                    for item in doc_row.get("missing_args", []):
                        role_breakdown[(item["event_type"], item["role"])]["FN_arg"] += 1
                    for item in doc_row.get("spurious_args", []):
                        role_breakdown[(item["event_type"], item["role"])]["FP_arg"] += 1
                    for item in doc_row.get("role_confusions", []):
                        role_breakdown[(item["event_type"], item["gold_role"])]["Role_confusion"] += 1
                    for item in doc_row.get("value_mismatches", []):
                        role_breakdown[(item["event_type"], item["role"])]["Value_mismatch"] += 1

                    impact_score = (
                        len(tags)
                        + len(doc_row.get("unmatched_gold_indices", []))
                        + len(doc_row.get("unmatched_pred_indices", []))
                        + len(doc_row.get("missing_args", []))
                        + len(doc_row.get("spurious_args", []))
                    )
                    error_cases.append(
                        {
                            "dataset": dataset_name,
                            "model": prediction_source.model,
                            "method": prediction_source.method,
                            "run_id": prediction_source.run_id,
                            "repair_level": level,
                            "doc_id": doc_row["doc_id"],
                            "text": doc_row.get("text", ""),
                            "gold": doc_row.get("gold_events", []),
                            "pred_raw": doc_row.get("pred_raw", ""),
                            "pred_repaired": doc_row.get("pred_repaired", {}),
                            "error_tags": tags,
                            "impact_score": impact_score,
                        }
                    )

                confusion_rows = [
                    {"gold_event_type": gold_type, "pred_event_type": pred_type, "count": count}
                    for (gold_type, pred_type), count in sorted(confusion_counter.items(), key=lambda item: (-item[1], item[0]))
                ]
                role_rows = [
                    {
                        "event_type": event_type,
                        "role": role,
                        "FN_arg": counter.get("FN_arg", 0),
                        "FP_arg": counter.get("FP_arg", 0),
                        "Role_confusion": counter.get("Role_confusion", 0),
                        "Value_mismatch": counter.get("Value_mismatch", 0),
                    }
                    for (event_type, role), counter in sorted(role_breakdown.items())
                ]
                sorted_cases = sorted(error_cases, key=lambda item: (-item["impact_score"], item["doc_id"]))
                summary = {
                    "dataset": dataset_name,
                    "model": prediction_source.model,
                    "method": prediction_source.method,
                    "run_id": prediction_source.run_id,
                    "repair_level": level,
                    "docs": len(doc_rows),
                    "tag_frequency": dict(sorted(tag_counter.items())),
                    "top_confusions": confusion_rows[:10],
                }

                output_dir = stage_dir(
                    config,
                    "taxonomy",
                    dataset=dataset_name,
                    model=prediction_source.model,
                    method=prediction_source.method,
                    run_id=prediction_source.run_id,
                    level=level,
                )
                write_json(output_dir / "taxonomy_summary.json", summary)
                write_csv(output_dir / "confusion_matrix.csv", confusion_rows)
                write_csv(output_dir / "role_error_breakdown.csv", role_rows)
                write_jsonl(output_dir / "error_cases.jsonl", sorted_cases[:top_n])
                logger.info(
                    "taxonomy dataset=%s model=%s method=%s run_id=%s level=%s docs=%s",
                    dataset_name,
                    prediction_source.model,
                    prediction_source.method,
                    prediction_source.run_id,
                    level,
                    len(doc_rows),
                )
