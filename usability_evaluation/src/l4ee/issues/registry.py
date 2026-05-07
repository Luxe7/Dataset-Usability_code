"""Unified issue-code registry, mapping, and issue collectors."""

from __future__ import annotations

from collections import Counter
from typing import Any

from l4ee.core.models import DatasetSchema
from l4ee.semantics.rules import normalize_text


JsonDict = dict[str, Any]


STRUCTURAL_ISSUE_CODES = [
    "JSON_PARSE_ERROR",
    "TRUNCATED_OUTPUT",
    "EVENTS_STRUCTURE_ERROR",
    "EVENT_TYPE_ERROR",
    "ARGUMENTS_STRUCTURE_ERROR",
    "ROLE_ERROR",
    "VALUE_ERROR",
    "OFFSET_ERROR",
]

SELF_QUALITY_ISSUE_CODES = [
    "EMPTY_EVENT",
    "EMPTY_ARGUMENT",
    "DUPLICATE_EVENT",
    "DUPLICATE_ARGUMENT",
]

CONTENT_ISSUE_CODES = [
    "MISSING_EVENT",
    "HALLUCINATED_EVENT",
    "EVENT_TYPE_CONFUSION",
    "MISSING_ARGUMENT",
    "SPURIOUS_ARGUMENT",
    "ROLE_CONFUSION",
    "VALUE_MISMATCH",
    "BOUNDARY_OVERFLOW",
]

LEAF_TO_STRUCTURAL_ISSUE: dict[str, str] = {
    "EMPTY_OUTPUT": "JSON_PARSE_ERROR",
    "NON_JSON_PREFIX": "JSON_PARSE_ERROR",
    "NON_JSON_SUFFIX": "JSON_PARSE_ERROR",
    "UNCLOSED_BRACE": "JSON_PARSE_ERROR",
    "UNBALANCED_QUOTES": "JSON_PARSE_ERROR",
    "INVALID_JSON": "JSON_PARSE_ERROR",
    "TRUNCATED_OUTPUT": "TRUNCATED_OUTPUT",
    "MISSING_EVENTS_FIELD": "EVENTS_STRUCTURE_ERROR",
    "EVENT_NOT_LIST": "EVENTS_STRUCTURE_ERROR",
    "MISSING_EVENT_TYPE": "EVENT_TYPE_ERROR",
    "ILLEGAL_EVENT_TYPE": "EVENT_TYPE_ERROR",
    "MISSING_ARGUMENTS_FIELD": "ARGUMENTS_STRUCTURE_ERROR",
    "ARGUMENT_NOT_LIST": "ARGUMENTS_STRUCTURE_ERROR",
    "MISSING_ROLE": "ROLE_ERROR",
    "ILLEGAL_ROLE": "ROLE_ERROR",
    "ROLE_TYPE_MISMATCH": "ROLE_ERROR",
    "MISSING_VALUE": "VALUE_ERROR",
    "OFFSET_FORMAT_ERROR": "OFFSET_ERROR",
    "OFFSET_OUT_OF_RANGE": "OFFSET_ERROR",
}

DEFAULT_ISSUE_LEVELS: dict[str, float] = {
    "JSON_PARSE_ERROR": 4.0,
    "TRUNCATED_OUTPUT": 4.0,
    "EVENTS_STRUCTURE_ERROR": 3.8,
    "EVENT_TYPE_ERROR": 3.0,
    "ARGUMENTS_STRUCTURE_ERROR": 3.2,
    "ROLE_ERROR": 2.4,
    "VALUE_ERROR": 1.8,
    "OFFSET_ERROR": 2.6,
    "EMPTY_EVENT": 2.4,
    "EMPTY_ARGUMENT": 1.4,
    "DUPLICATE_EVENT": 2.0,
    "DUPLICATE_ARGUMENT": 1.2,
    "MISSING_EVENT": 2.8,
    "HALLUCINATED_EVENT": 3.0,
    "EVENT_TYPE_CONFUSION": 3.0,
    "MISSING_ARGUMENT": 2.0,
    "SPURIOUS_ARGUMENT": 2.0,
    "ROLE_CONFUSION": 2.2,
    "VALUE_MISMATCH": 1.8,
    "BOUNDARY_OVERFLOW": 2.6,
}


def sorted_counter(counter: Counter[str]) -> dict[str, int]:
    return {key: int(counter[key]) for key in sorted(counter)}


def merge_issue_counts(*counters: Counter[str]) -> Counter[str]:
    merged: Counter[str] = Counter()
    for counter in counters:
        merged.update(counter)
    return merged


def structural_issue_counts_from_leaf_counts(leaf_counts: Counter[str]) -> Counter[str]:
    issue_counts: Counter[str] = Counter()
    for code, count in leaf_counts.items():
        issue_code = LEAF_TO_STRUCTURAL_ISSUE.get(code)
        if issue_code:
            issue_counts[issue_code] += int(count)
    return issue_counts


def _normalize_span(payload: Any) -> tuple[int | None, int | None]:
    if isinstance(payload, dict):
        offset = payload.get("offset")
        if isinstance(offset, list) and len(offset) == 2 and all(isinstance(value, int) for value in offset):
            return int(offset[0]), int(offset[1])
        start = payload.get("start")
        end = payload.get("end")
        if isinstance(start, int) and isinstance(end, int):
            return int(start), int(end)
    return None, None


def _argument_signature(argument: JsonDict, schema: DatasetSchema) -> tuple[str, str, int | None, int | None]:
    role = str(argument.get("role", "")).strip()
    value = normalize_text(str(argument.get("value", argument.get("text", "")) or ""), schema)
    start, end = _normalize_span(argument)
    return role, value, start, end


def _trigger_signature(event: JsonDict, schema: DatasetSchema) -> tuple[str, int | None, int | None]:
    trigger = event.get("trigger")
    if isinstance(trigger, dict):
        text = normalize_text(str(trigger.get("text", "") or ""), schema)
        start, end = _normalize_span(trigger)
        return text, start, end
    if isinstance(trigger, str):
        return normalize_text(trigger, schema), None, None
    return "", None, None


def _event_similarity(event_a: JsonDict, event_b: JsonDict, schema: DatasetSchema) -> float:
    if str(event_a.get("event_type", "")).strip() != str(event_b.get("event_type", "")).strip():
        return 0.0
    args_a = {signature for signature in (_argument_signature(argument, schema) for argument in event_a.get("arguments", []) or []) if signature[0] or signature[1]}
    args_b = {signature for signature in (_argument_signature(argument, schema) for argument in event_b.get("arguments", []) or []) if signature[0] or signature[1]}
    trigger_a = _trigger_signature(event_a, schema)
    trigger_b = _trigger_signature(event_b, schema)
    if trigger_a == trigger_b and any(trigger_a):
        if not args_a and not args_b:
            return 1.0
        overlap = len(args_a & args_b)
        total = len(args_a) + len(args_b)
        return (2.0 * overlap / total) if total else 1.0
    if not args_a and not args_b:
        return 0.0
    overlap = len(args_a & args_b)
    total = len(args_a) + len(args_b)
    return (2.0 * overlap / total) if total else 0.0


def inspect_self_issue_counts(parsed_output: JsonDict | None, schema: DatasetSchema, threshold: float) -> Counter[str]:
    issue_counts: Counter[str] = Counter()
    if not isinstance(parsed_output, dict):
        return issue_counts
    events = parsed_output.get("events")
    if not isinstance(events, list):
        return issue_counts

    seen_events: list[JsonDict] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("event_type", "")).strip()
        trigger_text, trigger_start, trigger_end = _trigger_signature(event, schema)
        arguments = event.get("arguments", []) or []
        if not isinstance(arguments, list):
            arguments = []

        seen_args: set[tuple[str, str, int | None, int | None]] = set()
        non_empty_args = 0
        for argument in arguments:
            if not isinstance(argument, dict):
                continue
            signature = _argument_signature(argument, schema)
            role, value, start, end = signature
            if not role and not value and start is None and end is None:
                issue_counts["EMPTY_ARGUMENT"] += 1
                continue
            non_empty_args += 1
            if signature in seen_args:
                issue_counts["DUPLICATE_ARGUMENT"] += 1
            else:
                seen_args.add(signature)

        if not event_type and not non_empty_args and not trigger_text and trigger_start is None and trigger_end is None:
            issue_counts["EMPTY_EVENT"] += 1
            continue

        if any(_event_similarity(event, existing, schema) >= threshold for existing in seen_events):
            issue_counts["DUPLICATE_EVENT"] += 1
        else:
            seen_events.append(event)

    return issue_counts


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


def find_type_confusions(doc_row: JsonDict, schema: DatasetSchema) -> list[tuple[str, str]]:
    gold_events = doc_row.get("gold_events", [])
    pred_events = doc_row.get("pred_events", [])
    unmatched_gold = doc_row.get("unmatched_gold_indices", [])
    unmatched_pred = doc_row.get("unmatched_pred_indices", [])
    confusions: list[tuple[str, str]] = []
    for gold_index in unmatched_gold:
        gold_event = gold_events[gold_index]
        gold_signatures = Counter(_argument_signature(argument, schema)[:2] for argument in gold_event.get("arguments", []) or [] if isinstance(argument, dict))
        best_overlap = 0
        best_type = None
        for pred_index in unmatched_pred:
            pred_event = pred_events[pred_index]
            pred_signatures = Counter(_argument_signature(argument, schema)[:2] for argument in pred_event.get("arguments", []) or [] if isinstance(argument, dict))
            overlap = sum((gold_signatures & pred_signatures).values())
            if overlap > best_overlap and gold_event.get("event_type") != pred_event.get("event_type"):
                best_overlap = overlap
                best_type = pred_event.get("event_type", "")
        if best_overlap > 0 and best_type is not None:
            confusions.append((gold_event.get("event_type", ""), best_type))
    return confusions


def collect_content_issue_counts(doc_row: JsonDict, schema: DatasetSchema) -> Counter[str]:
    issue_counts: Counter[str] = Counter()
    issue_counts["MISSING_EVENT"] += len(doc_row.get("unmatched_gold_indices", []))
    issue_counts["HALLUCINATED_EVENT"] += len(doc_row.get("unmatched_pred_indices", []))
    issue_counts["EVENT_TYPE_CONFUSION"] += len(find_type_confusions(doc_row, schema))
    issue_counts["MISSING_ARGUMENT"] += len(doc_row.get("missing_args", []))
    issue_counts["SPURIOUS_ARGUMENT"] += len(doc_row.get("spurious_args", []))
    issue_counts["ROLE_CONFUSION"] += len(doc_row.get("role_confusions", []))
    issue_counts["VALUE_MISMATCH"] += len(doc_row.get("value_mismatches", []))

    text = str(doc_row.get("text", ""))
    boundary_count = 0
    for event in doc_row.get("pred_events", []):
        trigger = event.get("trigger", {})
        if isinstance(trigger, dict) and _span_invalid(trigger, text):
            boundary_count += 1
        for argument in event.get("arguments", []):
            if isinstance(argument, dict) and _span_invalid(argument, text):
                boundary_count += 1
    if boundary_count:
        issue_counts["BOUNDARY_OVERFLOW"] += boundary_count
    return issue_counts
