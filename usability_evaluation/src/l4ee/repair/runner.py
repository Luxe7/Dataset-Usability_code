"""Repair stage."""

from __future__ import annotations

import json
import re
from collections import Counter
from copy import deepcopy
from typing import Any

from l4ee.core.config import ExperimentConfig
from l4ee.core.logging_utils import get_logger
from l4ee.core.models import DatasetSchema
from l4ee.core.paths import stage_dir
from l4ee.issues.registry import inspect_self_issue_counts, merge_issue_counts, sorted_counter, structural_issue_counts_from_leaf_counts
from l4ee.io.files import iter_jsonl, write_json, write_jsonl
from l4ee.semantics.rules import normalize_text
from l4ee.validate.runner import extract_json_candidate, parse_raw_output, validate_prediction_output


JsonDict = dict[str, Any]

_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")

REPAIR_JSON_CODES = {"JSON_PARSE_ERROR", "TRUNCATED_OUTPUT"}
REPAIR_SCHEMA_CODES = {"EVENTS_STRUCTURE_ERROR", "ARGUMENTS_STRUCTURE_ERROR"}
MAP_ENUM_CODES = {"EVENT_TYPE_ERROR", "ROLE_ERROR", "VALUE_ERROR"}
CLEANUP_CODES = MAP_ENUM_CODES | {"EMPTY_EVENT", "EMPTY_ARGUMENT", "DUPLICATE_EVENT", "DUPLICATE_ARGUMENT"}

ACTION_MIN_LEVEL = {
    "repair_json": 1,
    "repair_schema": 2,
    "map_enums": 3,
    "cleanup_prediction": 4,
}
ACTION_PRIORITY = ("repair_json", "repair_schema", "map_enums", "cleanup_prediction")
ACTION_TRIGGER_CODES = {
    "repair_json": REPAIR_JSON_CODES,
    "repair_schema": REPAIR_SCHEMA_CODES,
    "map_enums": MAP_ENUM_CODES,
    "cleanup_prediction": CLEANUP_CODES,
}


def _trace(action: str, detail: JsonDict | None = None) -> JsonDict:
    return {"action": action, "detail": detail or {}}


def repair_json(raw_output: str) -> tuple[JsonDict | None, list[JsonDict]]:
    """Deterministically repair common JSON formatting issues."""

    trace: list[JsonDict] = []
    candidate, errors = extract_json_candidate(raw_output)
    text = candidate.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    if text != candidate:
        trace.append(_trace("replace_smart_quotes"))
    if "NON_JSON_PREFIX" in errors or "NON_JSON_SUFFIX" in errors:
        trace.append(_trace("strip_non_json_prefix_suffix"))

    fixed = _TRAILING_COMMA_RE.sub(r"\1", text)
    if fixed != text:
        trace.append(_trace("remove_trailing_commas"))
        text = fixed

    left_braces = text.count("{")
    right_braces = text.count("}")
    if left_braces > right_braces:
        text = text + ("}" * (left_braces - right_braces))
        trace.append(_trace("append_missing_right_brace", {"count": left_braces - right_braces}))

    left_brackets = text.count("[")
    right_brackets = text.count("]")
    if left_brackets > right_brackets:
        text = text + ("]" * (left_brackets - right_brackets))
        trace.append(_trace("append_missing_right_bracket", {"count": left_brackets - right_brackets}))

    if text.count('"') % 2 == 1:
        text = text + '"'
        trace.append(_trace("append_missing_quote"))

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None, trace + [_trace("json_repair_failed")]
    if not isinstance(parsed, dict):
        return None, trace + [_trace("json_repair_non_object")]
    return parsed, trace


def repair_schema(parsed_output: JsonDict | None) -> tuple[JsonDict | None, list[JsonDict], JsonDict]:
    """Repair schema shape without changing semantics."""

    if parsed_output is None:
        return None, [], {"num_fields_added": 0}

    repaired = deepcopy(parsed_output)
    trace: list[JsonDict] = []
    fields_added = 0

    events = repaired.get("events")
    if events is None:
        repaired["events"] = []
        trace.append(_trace("add_missing_events_field"))
        fields_added += 1
    elif isinstance(events, dict):
        repaired["events"] = [events]
        trace.append(_trace("wrap_single_event_object"))
    elif not isinstance(events, list):
        repaired["events"] = []
        trace.append(_trace("replace_invalid_events_field"))
        fields_added += 1

    for index, event in enumerate(repaired.get("events", [])):
        if not isinstance(event, dict):
            repaired["events"][index] = {"event_type": "", "arguments": []}
            trace.append(_trace("replace_invalid_event_object", {"index": index}))
            fields_added += 2
            continue
        if "arguments" not in event:
            event["arguments"] = []
            trace.append(_trace("add_missing_arguments_field", {"index": index}))
            fields_added += 1
        elif isinstance(event["arguments"], dict):
            event["arguments"] = [event["arguments"]]
            trace.append(_trace("wrap_single_argument_object", {"index": index}))
        elif not isinstance(event["arguments"], list):
            event["arguments"] = []
            trace.append(_trace("replace_invalid_arguments_field", {"index": index}))
            fields_added += 1

    return repaired, trace, {"num_fields_added": fields_added}


def map_enums(parsed_output: JsonDict | None, schema: DatasetSchema) -> tuple[JsonDict | None, list[JsonDict]]:
    """Map event types and roles to canonical schema names."""

    if parsed_output is None:
        return None, []
    repaired = deepcopy(parsed_output)
    events = repaired.get("events", [])
    trace: list[JsonDict] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        old_event_type = str(event.get("event_type", ""))
        new_event_type = schema.canonicalize_event_type(old_event_type)
        if new_event_type != old_event_type:
            trace.append(_trace("map_event_type", {"from": old_event_type, "to": new_event_type}))
            event["event_type"] = new_event_type
        for argument in event.get("arguments", []) or []:
            if not isinstance(argument, dict):
                continue
            old_role = str(argument.get("role", ""))
            new_role = schema.canonicalize_role(old_role)
            if new_role != old_role:
                trace.append(_trace("map_role", {"from": old_role, "to": new_role}))
                argument["role"] = new_role
            value = argument.get("value", argument.get("text"))
            normalized = normalize_text(str(value or ""), schema)
            if normalized != str(value or ""):
                trace.append(_trace("normalize_value", {"role": argument.get("role", ""), "value": str(value or "")}))
                argument["value"] = normalized
    return repaired, trace


def event_similarity(event_a: JsonDict, event_b: JsonDict) -> float:
    """Compute a simple similarity score for deduplication."""

    if event_a.get("event_type") != event_b.get("event_type"):
        return 0.0
    args_a = {(argument.get("role"), argument.get("value")) for argument in event_a.get("arguments", []) if isinstance(argument, dict)}
    args_b = {(argument.get("role"), argument.get("value")) for argument in event_b.get("arguments", []) if isinstance(argument, dict)}
    if not args_a and not args_b:
        return 1.0
    overlap = len(args_a & args_b)
    return (2 * overlap) / (len(args_a) + len(args_b)) if (args_a or args_b) else 0.0


def dedup_events(events: list[JsonDict], threshold: float) -> tuple[list[JsonDict], list[JsonDict], JsonDict]:
    """Deduplicate repeated events inside one prediction."""

    kept: list[JsonDict] = []
    trace: list[JsonDict] = []
    removed_events = 0
    removed_arguments = 0
    duplicate_events = 0
    duplicate_arguments = 0

    for event in events:
        if not isinstance(event, dict):
            removed_events += 1
            trace.append(_trace("remove_non_object_event"))
            continue

        deduped_args: list[JsonDict] = []
        seen_args: set[tuple[str, str]] = set()
        for argument in event.get("arguments", []) or []:
            if not isinstance(argument, dict):
                removed_arguments += 1
                continue
            signature = (str(argument.get("role", "")), str(argument.get("value", argument.get("text", ""))))
            if signature in seen_args:
                duplicate_arguments += 1
                removed_arguments += 1
                trace.append(_trace("remove_duplicate_argument", {"event_type": event.get("event_type", ""), "role": signature[0]}))
                continue
            seen_args.add(signature)
            deduped_args.append(argument)
        event["arguments"] = deduped_args

        is_duplicate = any(event_similarity(event, existing) >= threshold for existing in kept)
        if is_duplicate:
            duplicate_events += 1
            removed_events += 1
            trace.append(_trace("remove_duplicate_event", {"event_type": event.get("event_type", "")}))
            continue
        kept.append(event)

    stats = {
        "num_events_removed": removed_events,
        "num_args_removed": removed_arguments,
        "duplicate_events": duplicate_events,
        "duplicate_arguments": duplicate_arguments,
    }
    return kept, trace, stats


def cleanup_prediction(
    parsed_output: JsonDict | None,
    schema: DatasetSchema,
    threshold: float,
) -> tuple[JsonDict | None, list[JsonDict], JsonDict]:
    """Apply deterministic cleanup, invalid removal, and deduplication."""

    if parsed_output is None:
        return None, [], {
            "num_events_removed": 0,
            "num_args_removed": 0,
            "duplicate_events": 0,
            "duplicate_arguments": 0,
        }

    parsed_output = deepcopy(parsed_output)
    cleaned_events: list[JsonDict] = []
    trace: list[JsonDict] = []
    removed_events = 0
    removed_arguments = 0

    for event in parsed_output.get("events", []) or []:
        if not isinstance(event, dict):
            removed_events += 1
            trace.append(_trace("remove_non_object_event"))
            continue
        event_type = str(event.get("event_type", "")).strip()
        if not event_type or (schema.event_types and event_type not in schema.event_types):
            removed_events += 1
            trace.append(_trace("remove_invalid_event_type", {"event_type": event_type}))
            continue
        arguments = []
        for argument in event.get("arguments", []) or []:
            if not isinstance(argument, dict):
                removed_arguments += 1
                continue
            role = str(argument.get("role", "")).strip()
            value = str(argument.get("value", argument.get("text", ""))).strip()
            if not role or not value:
                removed_arguments += 1
                trace.append(_trace("remove_empty_argument", {"event_type": event_type}))
                continue
            allowed_roles = schema.allowed_roles(event_type)
            if allowed_roles and role not in allowed_roles:
                removed_arguments += 1
                trace.append(_trace("remove_out_of_schema_argument", {"event_type": event_type, "role": role}))
                continue
            argument["value"] = value
            arguments.append(argument)
        if not arguments and not event.get("trigger"):
            removed_events += 1
            trace.append(_trace("remove_empty_event", {"event_type": event_type}))
            continue
        event["arguments"] = arguments
        cleaned_events.append(event)

    deduped_events, dedup_trace, dedup_stats = dedup_events(cleaned_events, threshold)
    trace.extend(dedup_trace)
    repaired = {"events": deduped_events}
    return repaired, trace, {
        "num_events_removed": removed_events + dedup_stats["num_events_removed"],
        "num_args_removed": removed_arguments + dedup_stats["num_args_removed"],
        "duplicate_events": dedup_stats["duplicate_events"],
        "duplicate_arguments": dedup_stats["duplicate_arguments"],
    }


def _payload_signature(payload: JsonDict | None) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _evaluate_repair_state(
    parsed_output: JsonDict | None,
    schema: DatasetSchema,
    text: str,
    threshold: float,
    pending_parse_errors: Counter[str] | None,
) -> JsonDict:
    validation = validate_prediction_output(parsed_output, schema, text)
    leaf_error_counts = Counter(pending_parse_errors or {})
    leaf_error_counts.update(validation["error_codes"])
    structure_issue_counts = structural_issue_counts_from_leaf_counts(leaf_error_counts)
    self_issue_counts = inspect_self_issue_counts(parsed_output, schema, threshold)
    issue_counts = merge_issue_counts(structure_issue_counts, self_issue_counts)
    return {
        "validation": validation,
        "leaf_error_counts": leaf_error_counts,
        "structure_issue_counts": structure_issue_counts,
        "self_issue_counts": self_issue_counts,
        "issue_counts": issue_counts,
    }


def _has_trigger_code(issue_counts: Counter[str], action_name: str) -> bool:
    return any(code in ACTION_TRIGGER_CODES[action_name] for code in issue_counts)


def apply_repair_pipeline(
    row: JsonDict,
    schema: DatasetSchema,
    level: int,
    threshold: float,
) -> JsonDict:
    """Apply error-code-driven repair actions up to the configured level."""

    trace: list[JsonDict] = []
    fields_added = 0
    initial_parse = parse_raw_output(str(row.get("raw_output", "")))
    parsed_output = deepcopy(initial_parse["parsed"]) if initial_parse["parsed"] is not None else None
    pending_parse_errors: Counter[str] = Counter(initial_parse["error_codes"])
    cleanup_stats = {
        "num_events_removed": 0,
        "num_args_removed": 0,
        "duplicate_events": 0,
        "duplicate_arguments": 0,
    }
    text = str(row.get("text", ""))

    if level > 0:
        attempted_actions: set[str] = set()
        while True:
            state = _evaluate_repair_state(parsed_output, schema, text, threshold, pending_parse_errors)
            next_action = None
            for action_name in ACTION_PRIORITY:
                if ACTION_MIN_LEVEL[action_name] > level:
                    continue
                if action_name in attempted_actions:
                    continue
                if _has_trigger_code(state["issue_counts"], action_name):
                    next_action = action_name
                    break
            if next_action is None:
                break

            attempted_actions.add(next_action)
            before_signature = _payload_signature(parsed_output)
            if next_action == "repair_json":
                repaired_json, json_trace = repair_json(str(row.get("raw_output", "")))
                trace.extend(json_trace)
                if repaired_json is not None:
                    parsed_output = repaired_json
                    pending_parse_errors = Counter()
            elif next_action == "repair_schema":
                parsed_output, schema_trace, schema_stats = repair_schema(parsed_output)
                trace.extend(schema_trace)
                fields_added += int(schema_stats["num_fields_added"])
            elif next_action == "map_enums":
                parsed_output, enum_trace = map_enums(parsed_output, schema)
                trace.extend(enum_trace)
            elif next_action == "cleanup_prediction":
                parsed_output, cleanup_trace, cleanup_delta = cleanup_prediction(parsed_output, schema, threshold)
                trace.extend(cleanup_trace)
                for key in cleanup_stats:
                    cleanup_stats[key] += int(cleanup_delta.get(key, 0))

            after_signature = _payload_signature(parsed_output)
            if before_signature == after_signature and next_action != "repair_json":
                continue

    final_state = _evaluate_repair_state(parsed_output, schema, text, threshold, pending_parse_errors)
    validation = final_state["validation"]
    leaf_error_counts = final_state["leaf_error_counts"]
    structure_issue_counts = final_state["structure_issue_counts"]
    self_issue_counts = final_state["self_issue_counts"]
    issue_counts = final_state["issue_counts"]
    action_types = [item["action"] for item in trace]
    return {
        **row,
        "repair_level": level,
        "repaired_output": validation["validated_output"] if validation["validated_output"] is not None else parsed_output,
        "repair_actions_count": len(trace),
        "repair_action_types": action_types,
        "num_events_removed": cleanup_stats["num_events_removed"],
        "num_args_removed": cleanup_stats["num_args_removed"],
        "num_fields_added": fields_added,
        "repair_trace": trace,
        "repair_schema_ok": validation["schema_ok"],
        "repair_leaf_error_codes": sorted(leaf_error_counts),
        "repair_leaf_error_counts": sorted_counter(leaf_error_counts),
        "repair_structure_issue_codes": sorted(structure_issue_counts),
        "repair_structure_issue_counts": sorted_counter(structure_issue_counts),
        "repair_self_issue_codes": sorted(self_issue_counts),
        "repair_self_issue_counts": sorted_counter(self_issue_counts),
        "repair_error_codes": sorted(issue_counts),
        "repair_error_code_counts": sorted_counter(issue_counts),
        "duplicate_event_count": cleanup_stats.get("duplicate_events", 0),
        "duplicate_argument_count": cleanup_stats.get("duplicate_arguments", 0),
    }


def run_repair(config: ExperimentConfig) -> None:
    """Run all configured repair levels for every validated prediction file."""

    logger = get_logger(config, "repair")
    levels = sorted(set(int(level) for level in config.repair.get("levels", [0, 1, 2, 3, 4])))
    threshold = float(config.repair.get("dedup_similarity_threshold", 0.8))

    for dataset_name, dataset_config in config.dataset_configs.items():
        schema_payload = json.loads((stage_dir(config, "normalized", dataset=dataset_name) / "schema.json").read_text(encoding="utf-8"))
        schema = DatasetSchema.from_payload(schema_payload, dataset_name)

        for prediction_source in dataset_config.predictions:
            validated_path = stage_dir(
                config,
                "validated",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            ) / "validated_pred.jsonl"
            rows = list(iter_jsonl(validated_path))
            trace_rows: list[JsonDict] = []
            summary_rows: list[JsonDict] = []

            for level in levels:
                repaired_rows = [apply_repair_pipeline(row, schema, level, threshold) for row in rows]
                run_out = stage_dir(
                    config,
                    "repaired",
                    dataset=dataset_name,
                    model=prediction_source.model,
                    method=prediction_source.method,
                    run_id=prediction_source.run_id,
                )
                output_path = run_out / f"repaired_level_{level}.jsonl"
                write_jsonl(output_path, repaired_rows)

                summary = {
                    "dataset": dataset_name,
                    "model": prediction_source.model,
                    "method": prediction_source.method,
                    "run_id": prediction_source.run_id,
                    "repair_level": level,
                    "docs": len(repaired_rows),
                    "repair_schema_ok_rate": sum(int(row["repair_schema_ok"]) for row in repaired_rows) / len(repaired_rows) if repaired_rows else 0.0,
                    "repair_cost_avg": sum(int(row["repair_actions_count"]) for row in repaired_rows) / len(repaired_rows) if repaired_rows else 0.0,
                    "avg_events_removed": sum(int(row["num_events_removed"]) for row in repaired_rows) / len(repaired_rows) if repaired_rows else 0.0,
                    "avg_args_removed": sum(int(row["num_args_removed"]) for row in repaired_rows) / len(repaired_rows) if repaired_rows else 0.0,
                }
                summary_rows.append(summary)
                for row in repaired_rows:
                    trace_rows.append(
                        {
                            "dataset": dataset_name,
                            "model": prediction_source.model,
                            "method": prediction_source.method,
                            "run_id": prediction_source.run_id,
                            "repair_level": level,
                            "doc_id": row["doc_id"],
                            "repair_trace": row["repair_trace"],
                        }
                    )
                logger.info(
                    "repaired dataset=%s model=%s method=%s run_id=%s level=%s docs=%s schema_ok=%.4f",
                    dataset_name,
                    prediction_source.model,
                    prediction_source.method,
                    prediction_source.run_id,
                    level,
                    len(repaired_rows),
                    summary["repair_schema_ok_rate"],
                )

            run_out = stage_dir(
                config,
                "repaired",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            )
            write_jsonl(run_out / "repair_trace.jsonl", trace_rows)
            write_json(run_out / "repair_summary.json", summary_rows)
