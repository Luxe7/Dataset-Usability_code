"""Validation stage."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from typing import Any

from l4ee.core.config import ExperimentConfig
from l4ee.core.logging_utils import get_logger
from l4ee.core.models import DatasetSchema, NormalizedPrediction
from l4ee.core.paths import stage_dir
from l4ee.issues.registry import inspect_self_issue_counts, merge_issue_counts, sorted_counter, structural_issue_counts_from_leaf_counts
from l4ee.io.files import iter_jsonl, write_json, write_jsonl


JsonDict = dict[str, Any]

PARSE_ERROR_CODES = {
    "INVALID_JSON",
    "NON_JSON_PREFIX",
    "NON_JSON_SUFFIX",
    "UNCLOSED_BRACE",
    "UNBALANCED_QUOTES",
    "EMPTY_OUTPUT",
    "TRUNCATED_OUTPUT",
}

SCHEMA_ERROR_CODES = {
    "MISSING_EVENTS_FIELD",
    "EVENT_NOT_LIST",
    "MISSING_EVENT_TYPE",
    "ILLEGAL_EVENT_TYPE",
    "MISSING_ARGUMENTS_FIELD",
    "ARGUMENT_NOT_LIST",
    "MISSING_ROLE",
    "MISSING_VALUE",
    "ILLEGAL_ROLE",
    "ROLE_TYPE_MISMATCH",
    "OFFSET_FORMAT_ERROR",
    "OFFSET_OUT_OF_RANGE",
}


def _coerce_span_bounds(raw_span: Any) -> tuple[int | None, int | None, bool]:
    """Safely read a [start, end] style span without raising on malformed input."""

    if raw_span is None:
        return None, None, True
    if not (isinstance(raw_span, list) and len(raw_span) == 2 and all(isinstance(item, int) for item in raw_span)):
        return None, None, False
    return int(raw_span[0]), int(raw_span[1]), True


def _find_occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    """Return all exact character-span matches for a substring."""

    if not text or not needle:
        return []
    matches: list[tuple[int, int]] = []
    start = 0
    while True:
        index = text.find(needle, start)
        if index < 0:
            break
        matches.append((index, index + len(needle)))
        start = index + 1
    return matches


def _select_nearest_occurrence(
    candidates: list[tuple[int, int]],
    start: int | None,
    end: int | None,
) -> tuple[int, int] | None:
    """Select the candidate span closest to the predicted bounds."""

    if not candidates:
        return None
    if start is None or end is None:
        return candidates[0]
    return min(
        candidates,
        key=lambda item: (abs(item[0] - start) + abs(item[1] - end), abs(item[0] - start), item[0]),
    )


def _ground_prediction_offsets(parsed_output: JsonDict | None, text: str) -> tuple[JsonDict | None, list[JsonDict]]:
    """Realign predicted offsets to exact spans in the source text when possible."""

    if parsed_output is None or not text:
        return parsed_output, []

    grounded = deepcopy(parsed_output)
    trace: list[JsonDict] = []

    for event_index, event in enumerate(grounded.get("events", []) or []):
        if not isinstance(event, dict):
            continue

        trigger = event.get("trigger")
        if isinstance(trigger, dict):
            trigger_text = str(trigger.get("text") or "").strip()
            trigger_start, trigger_end, trigger_ok = _coerce_span_bounds(
                trigger.get("offset") if trigger.get("offset") is not None else trigger.get("char_span")
            )
            if trigger_ok and trigger_text:
                candidate = _select_nearest_occurrence(_find_occurrences(text, trigger_text), trigger_start, trigger_end)
                if candidate is not None and candidate != (trigger_start, trigger_end):
                    trigger["offset"] = [candidate[0], candidate[1]]
                    trigger["start"] = candidate[0]
                    trigger["end"] = candidate[1]
                    trace.append(
                        {
                            "field": "trigger",
                            "event_index": event_index,
                            "text": trigger_text,
                            "from": [trigger_start, trigger_end],
                            "to": [candidate[0], candidate[1]],
                        }
                    )

        for argument_index, argument in enumerate(event.get("arguments", []) or []):
            if not isinstance(argument, dict):
                continue
            value = str(argument.get("text", argument.get("value", "")) or "").strip()
            start, end, offset_ok = _coerce_span_bounds(argument.get("offset"))
            if argument.get("offset") is None:
                if argument.get("start") is None and argument.get("end") is None:
                    start = None
                    end = None
                    offset_ok = True
                elif isinstance(argument.get("start"), int) and isinstance(argument.get("end"), int):
                    start = int(argument["start"])
                    end = int(argument["end"])
                    offset_ok = True
                else:
                    start = None
                    end = None
                    offset_ok = False
            if not offset_ok or not value:
                continue
            candidate = _select_nearest_occurrence(_find_occurrences(text, value), start, end)
            if candidate is not None and candidate != (start, end):
                argument["offset"] = [candidate[0], candidate[1]]
                argument["start"] = candidate[0]
                argument["end"] = candidate[1]
                trace.append(
                    {
                        "field": "argument",
                        "event_index": event_index,
                        "argument_index": argument_index,
                        "role": argument.get("role", ""),
                        "text": value,
                        "from": [start, end],
                        "to": [candidate[0], candidate[1]],
                    }
                )

    return grounded, trace


def extract_json_candidate(raw_output: str) -> tuple[str, list[str]]:
    """Extract the most likely JSON substring from raw model output."""

    stripped = raw_output.strip()
    errors: list[str] = []
    if not stripped:
        return "", ["EMPTY_OUTPUT"]

    start = stripped.find("{")
    end = stripped.rfind("}")
    candidate = stripped
    if start > 0:
        errors.append("NON_JSON_PREFIX")
    if end >= 0 and end < len(stripped) - 1:
        errors.append("NON_JSON_SUFFIX")
    if start >= 0 and end >= start:
        candidate = stripped[start : end + 1]
    return candidate, errors


def parse_raw_output(raw_output: str) -> JsonDict:
    """Parse raw model output and return parse diagnostics."""

    candidate, error_codes = extract_json_candidate(raw_output)
    result: JsonDict = {
        "parse_ok": False,
        "error_codes": list(error_codes),
        "parsed": None,
        "candidate": candidate,
        "truncated": False,
    }

    if "tokens truncated" in raw_output or "…tokens truncated…" in raw_output or raw_output.endswith("..."):
        result["truncated"] = True
        result["error_codes"].append("TRUNCATED_OUTPUT")

    if not candidate:
        return result

    if candidate.count("{") > candidate.count("}"):
        result["error_codes"].append("UNCLOSED_BRACE")
    if candidate.count('"') % 2 == 1:
        result["error_codes"].append("UNBALANCED_QUOTES")

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        result["error_codes"].append("INVALID_JSON")
        return result

    result["parse_ok"] = isinstance(parsed, dict)
    result["parsed"] = parsed if isinstance(parsed, dict) else None
    if not isinstance(parsed, dict):
        result["error_codes"].append("INVALID_JSON")
    return result


def validate_prediction_output(parsed_output: JsonDict | None, schema: DatasetSchema, text: str = "") -> JsonDict:
    """Validate parsed prediction output against the dataset schema."""

    errors: list[str] = []
    validated_output: JsonDict = {"events": []}
    global_roles = set(schema.all_roles())
    grounded_output, grounding_trace = _ground_prediction_offsets(parsed_output, text)
    parsed_output = grounded_output

    if parsed_output is None:
        return {"schema_ok": False, "error_codes": errors, "validated_output": None, "offset_grounding_trace": grounding_trace}

    if "events" not in parsed_output:
        errors.append("MISSING_EVENTS_FIELD")
        return {"schema_ok": False, "error_codes": errors, "validated_output": None, "offset_grounding_trace": grounding_trace}

    events = parsed_output.get("events")
    if not isinstance(events, list):
        errors.append("EVENT_NOT_LIST")
        return {"schema_ok": False, "error_codes": errors, "validated_output": None, "offset_grounding_trace": grounding_trace}

    validated_events: list[JsonDict] = []
    for event in events:
        if not isinstance(event, dict):
            errors.append("EVENT_NOT_LIST")
            continue
        event_type = event.get("event_type")
        if event_type is None:
            errors.append("MISSING_EVENT_TYPE")
            continue
        if not isinstance(event_type, str) or not event_type.strip():
            errors.append("MISSING_EVENT_TYPE")
            continue
        if schema.event_types and event_type not in schema.event_types:
            errors.append("ILLEGAL_EVENT_TYPE")

        arguments = event.get("arguments")
        if arguments is None:
            errors.append("MISSING_ARGUMENTS_FIELD")
            arguments = []
        if not isinstance(arguments, list):
            errors.append("ARGUMENT_NOT_LIST")
            arguments = []

        validated_arguments: list[JsonDict] = []
        for argument in arguments:
            if not isinstance(argument, dict):
                errors.append("ARGUMENT_NOT_LIST")
                continue
            role = argument.get("role")
            value = argument.get("value", argument.get("text"))
            if role is None:
                errors.append("MISSING_ROLE")
                continue
            if not isinstance(role, str) or not role.strip():
                errors.append("MISSING_ROLE")
                continue
            if value is None or not str(value).strip():
                errors.append("MISSING_VALUE")
                continue
            canonical_event_type = schema.canonicalize_event_type(str(event_type))
            canonical_role = schema.canonicalize_role(str(role))
            if global_roles and canonical_role not in global_roles:
                errors.append("ILLEGAL_ROLE")
            else:
                allowed_roles = schema.allowed_roles(canonical_event_type)
                if allowed_roles and canonical_role not in allowed_roles:
                    errors.append("ROLE_TYPE_MISMATCH")

            start = None
            end = None
            offset = argument.get("offset")
            if offset is not None:
                if not (isinstance(offset, list) and len(offset) == 2 and all(isinstance(item, int) for item in offset)):
                    errors.append("OFFSET_FORMAT_ERROR")
                else:
                    start = int(offset[0])
                    end = int(offset[1])
            elif argument.get("start") is not None or argument.get("end") is not None:
                if not (isinstance(argument.get("start"), int) and isinstance(argument.get("end"), int)):
                    errors.append("OFFSET_FORMAT_ERROR")
                else:
                    start = int(argument["start"])
                    end = int(argument["end"])

            if start is not None and end is not None:
                if start < 0 or end > len(text) or start >= end:
                    errors.append("OFFSET_OUT_OF_RANGE")

            if schema.event_types:
                allowed_roles = schema.allowed_roles(canonical_event_type)
            validated_argument = {
                "role": canonical_role,
                "value": str(value),
            }
            if start is not None and end is not None and not (start < 0 or end > len(text) or start >= end):
                validated_argument["start"] = start
                validated_argument["end"] = end
            validated_arguments.append(validated_argument)

        validated_event: JsonDict = {
            "event_type": schema.canonicalize_event_type(str(event_type)),
            "arguments": validated_arguments,
        }
        trigger = event.get("trigger")
        if isinstance(trigger, dict):
            trigger_start, trigger_end, trigger_ok = _coerce_span_bounds(
                trigger.get("offset") if trigger.get("offset") is not None else trigger.get("char_span")
            )
            if not trigger_ok:
                errors.append("OFFSET_FORMAT_ERROR")
            validated_event["trigger"] = {
                "text": trigger.get("text"),
                "start": trigger_start,
                "end": trigger_end,
            }
        validated_events.append(validated_event)

    validated_output["events"] = validated_events
    return {
        "schema_ok": not errors,
        "error_codes": errors,
        "validated_output": validated_output,
        "offset_grounding_trace": grounding_trace,
    }


def run_validate(config: ExperimentConfig) -> None:
    """Run parse and schema validation for every normalized prediction file."""

    logger = get_logger(config, "validate")
    for dataset_name, dataset_config in config.dataset_configs.items():
        schema_path = stage_dir(config, "normalized", dataset=dataset_name) / "schema.json"
        schema = DatasetSchema.from_payload(json.loads(schema_path.read_text(encoding="utf-8")), dataset_name)

        for prediction_source in dataset_config.predictions:
            normalized_path = stage_dir(
                config,
                "normalized",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            ) / "normalized_pred.jsonl"
            rows = [NormalizedPrediction.from_dict(row) for row in iter_jsonl(normalized_path)]

            validated_rows: list[JsonDict] = []
            validation_errors: list[JsonDict] = []
            error_counter: Counter[str] = Counter()
            parse_ok_count = 0
            schema_ok_count = 0
            truncated_count = 0

            for prediction in rows:
                parse_result = parse_raw_output(prediction.raw_output)
                schema_result = validate_prediction_output(parse_result["parsed"], schema, prediction.text)
                leaf_error_counts = Counter(parse_result["error_codes"] + schema_result["error_codes"])
                structure_issue_counts = structural_issue_counts_from_leaf_counts(leaf_error_counts)
                self_issue_counts = inspect_self_issue_counts(parse_result["parsed"], schema, float(config.repair.get("dedup_similarity_threshold", 0.8)))
                issue_counts = merge_issue_counts(structure_issue_counts, self_issue_counts)
                leaf_error_counter = Counter()
                leaf_error_counter.update(leaf_error_counts)
                error_counter.update(issue_counts)
                parse_ok_count += int(parse_result["parse_ok"])
                schema_ok_count += int(schema_result["schema_ok"])
                truncated_count += int(parse_result["truncated"])

                validated_row = prediction.to_dict()
                validated_row.update(
                    {
                        "parse_ok": parse_result["parse_ok"],
                        "schema_ok": schema_result["schema_ok"],
                        "truncated": parse_result["truncated"],
                        "leaf_error_codes": sorted(leaf_error_counts),
                        "leaf_error_counts": sorted_counter(leaf_error_counts),
                        "structure_issue_codes": sorted(structure_issue_counts),
                        "structure_issue_counts": sorted_counter(structure_issue_counts),
                        "self_issue_codes": sorted(self_issue_counts),
                        "self_issue_counts": sorted_counter(self_issue_counts),
                        "error_codes": sorted(issue_counts),
                        "error_code_counts": sorted_counter(issue_counts),
                        "offset_grounding_count": len(schema_result.get("offset_grounding_trace", [])),
                        "offset_grounding_trace": schema_result.get("offset_grounding_trace", []),
                        "validated_output": schema_result["validated_output"],
                    }
                )
                validated_rows.append(validated_row)
                if issue_counts:
                    validation_errors.append(
                        {
                            "dataset": dataset_name,
                            "model": prediction.model,
                            "method": prediction.method,
                            "run_id": prediction.run_id,
                            "doc_id": prediction.doc_id,
                            "leaf_error_codes": sorted(leaf_error_counts),
                            "error_codes": sorted(issue_counts),
                            "error_code_counts": sorted_counter(issue_counts),
                        }
                    )

            run_out = stage_dir(
                config,
                "validated",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            )
            summary = {
                "dataset": dataset_name,
                "model": prediction_source.model,
                "method": prediction_source.method,
                "run_id": prediction_source.run_id,
                "docs": len(rows),
                "parse_ok_rate": parse_ok_count / len(rows) if rows else 0.0,
                "schema_ok_rate": schema_ok_count / len(rows) if rows else 0.0,
                "avg_errors_per_doc": sum(sum(int(value) for value in row.get("error_code_counts", {}).values()) for row in validated_rows) / len(rows) if rows else 0.0,
                "avg_leaf_errors_per_doc": sum(sum(int(value) for value in row.get("leaf_error_counts", {}).values()) for row in validated_rows) / len(rows) if rows else 0.0,
                "avg_offset_grounding_per_doc": sum(int(row.get("offset_grounding_count", 0)) for row in validated_rows) / len(rows) if rows else 0.0,
                "truncation_rate": truncated_count / len(rows) if rows else 0.0,
                "error_code_frequency": sorted_counter(error_counter),
                "leaf_error_code_frequency": sorted_counter(sum((Counter(row.get("leaf_error_counts", {})) for row in validated_rows), Counter())),
            }
            write_jsonl(run_out / "validated_pred.jsonl", validated_rows)
            write_jsonl(run_out / "validation_errors.jsonl", validation_errors)
            write_json(run_out / "validation_summary.json", summary)
            logger.info(
                "validated dataset=%s model=%s method=%s run_id=%s docs=%s parse_ok=%.4f schema_ok=%.4f",
                dataset_name,
                prediction_source.model,
                prediction_source.method,
                prediction_source.run_id,
                len(rows),
                summary["parse_ok_rate"],
                summary["schema_ok_rate"],
            )
