#!/usr/bin/env python3
"""Summarize dataset and schema statistics for the event extraction corpora."""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
SCHEMA_DIR = ROOT / "schemas"
OUTPUT_DIR = ROOT / "outputs"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def as_docs(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        docs = payload.get("docs", [])
        if isinstance(docs, list):
            return [item for item in docs if isinstance(item, dict)]
    return []


def schema_path_for(dataset_name: str) -> Path:
    return SCHEMA_DIR / f"{dataset_name}_schema.json"


def schema_stats(dataset_name: str) -> dict[str, Any]:
    path = schema_path_for(dataset_name)
    if not path.exists():
        return {
            "schema_event_types": 0,
            "schema_role_slots": 0,
            "schema_unique_roles": 0,
            "schema_core_role_slots": 0,
        }

    payload = load_json(path)
    event_types = payload.get("event_types", {}) if isinstance(payload, dict) else {}
    if not isinstance(event_types, dict):
        event_types = {}

    role_slots = 0
    core_role_slots = 0
    unique_roles: set[str] = set()
    for spec in event_types.values():
        if not isinstance(spec, dict):
            continue
        roles = spec.get("roles", []) or []
        core_roles = spec.get("core_roles", []) or []
        role_slots += len(roles)
        core_role_slots += len(core_roles)
        unique_roles.update(str(role) for role in roles)

    return {
        "schema_event_types": len(event_types),
        "schema_role_slots": role_slots,
        "schema_unique_roles": len(unique_roles),
        "schema_core_role_slots": core_role_slots,
    }


def percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = (len(sorted_values) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = index - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def summarize_dataset(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    dataset_name = path.stem
    docs = as_docs(load_json(path))
    text_lengths = [len(str(doc.get("text", ""))) for doc in docs]
    event_counts: list[int] = []
    argument_counts: list[int] = []
    event_type_counter: Counter[str] = Counter()
    role_counter: Counter[str] = Counter()
    event_type_docs: dict[str, set[str]] = defaultdict(set)
    role_docs: dict[str, set[str]] = defaultdict(set)
    trigger_with_span = 0
    arguments_with_span = 0
    total_events = 0
    total_arguments = 0

    for doc in docs:
        doc_id = str(doc.get("doc_id", ""))
        events = doc.get("events", []) or []
        if not isinstance(events, list):
            events = []
        events = [event for event in events if isinstance(event, dict)]
        event_counts.append(len(events))
        doc_argument_count = 0

        for event in events:
            total_events += 1
            event_type = str(event.get("event_type", "")).strip() or "<EMPTY>"
            event_type_counter[event_type] += 1
            event_type_docs[event_type].add(doc_id)

            trigger = event.get("trigger")
            if isinstance(trigger, dict) and trigger.get("char_span") is not None:
                trigger_with_span += 1

            arguments = event.get("arguments", []) or []
            if not isinstance(arguments, list):
                arguments = []
            for argument in arguments:
                if not isinstance(argument, dict):
                    continue
                total_arguments += 1
                doc_argument_count += 1
                role = str(argument.get("role", "")).strip() or "<EMPTY>"
                role_counter[role] += 1
                role_docs[role].add(doc_id)
                if argument.get("char_span") is not None:
                    arguments_with_span += 1

        argument_counts.append(doc_argument_count)

    stats = {
        "dataset": dataset_name,
        "docs": len(docs),
        "docs_with_events": sum(1 for count in event_counts if count > 0),
        "events": total_events,
        "arguments": total_arguments,
        "actual_event_types": len(event_type_counter),
        "actual_roles": len(role_counter),
        "avg_events_per_doc": total_events / len(docs) if docs else 0.0,
        "avg_args_per_doc": total_arguments / len(docs) if docs else 0.0,
        "avg_args_per_event": total_arguments / total_events if total_events else 0.0,
        "avg_text_chars": statistics.mean(text_lengths) if text_lengths else 0.0,
        "median_text_chars": statistics.median(text_lengths) if text_lengths else 0.0,
        "p90_text_chars": percentile(text_lengths, 0.9),
        "max_text_chars": max(text_lengths) if text_lengths else 0,
        "trigger_span_coverage": trigger_with_span / total_events if total_events else 0.0,
        "arg_span_coverage": arguments_with_span / total_arguments if total_arguments else 0.0,
        **schema_stats(dataset_name),
    }

    event_rows = []
    for event_type, count in event_type_counter.most_common():
        event_rows.append(
            {
                "dataset": dataset_name,
                "event_type": event_type,
                "events": count,
                "docs": len(event_type_docs[event_type]),
                "share": count / total_events if total_events else 0.0,
            }
        )

    role_rows = []
    for role, count in role_counter.most_common():
        role_rows.append(
            {
                "dataset": dataset_name,
                "role": role,
                "arguments": count,
                "docs": len(role_docs[role]),
                "share": count / total_arguments if total_arguments else 0.0,
            }
        )

    return stats, event_rows, role_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 2) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(summary_rows: list[dict[str, Any]], event_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Dataset Statistics",
        "",
        "## Corpus Summary",
        "",
        "| dataset | docs | docs w/ events | events | args | schema event types | actual event types | schema role slots | actual roles | events/doc | args/event | avg chars | median chars |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            "| {dataset} | {docs} | {docs_with_events} | {events} | {arguments} | {schema_event_types} | {actual_event_types} | {schema_role_slots} | {actual_roles} | {events_per_doc} | {args_per_event} | {avg_chars} | {median_chars} |".format(
                dataset=row["dataset"],
                docs=row["docs"],
                docs_with_events=row["docs_with_events"],
                events=row["events"],
                arguments=row["arguments"],
                schema_event_types=row["schema_event_types"],
                actual_event_types=row["actual_event_types"],
                schema_role_slots=row["schema_role_slots"],
                actual_roles=row["actual_roles"],
                events_per_doc=fmt(row["avg_events_per_doc"]),
                args_per_event=fmt(row["avg_args_per_event"]),
                avg_chars=fmt(row["avg_text_chars"], 1),
                median_chars=fmt(row["median_text_chars"], 1),
            )
        )

    lines.extend(
        [
            "",
            "## Financial Dataset Event-Type Distribution",
            "",
        ]
    )
    for dataset_name in ("FinNews", "en_fin"):
        rows = [row for row in event_rows if row["dataset"] == dataset_name]
        lines.extend(
            [
                f"### {dataset_name}",
                "",
                "| event type | events | docs | share |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for row in rows:
            lines.append(
                f"| {row['event_type']} | {row['events']} | {row['docs']} | {float(row['share']):.2%} |"
            )
        lines.append("")

    (OUTPUT_DIR / "dataset_stats.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    summary_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    role_rows: list[dict[str, Any]] = []
    for path in sorted(DATASET_DIR.glob("*.json")):
        summary, events, roles = summarize_dataset(path)
        summary_rows.append(summary)
        event_rows.extend(events)
        role_rows.extend(roles)

    write_csv(OUTPUT_DIR / "dataset_stats.csv", summary_rows)
    write_csv(OUTPUT_DIR / "dataset_event_type_stats.csv", event_rows)
    write_csv(OUTPUT_DIR / "dataset_role_stats.csv", role_rows)
    write_markdown(summary_rows, event_rows)
    print(f"wrote {OUTPUT_DIR / 'dataset_stats.csv'}")
    print(f"wrote {OUTPUT_DIR / 'dataset_event_type_stats.csv'}")
    print(f"wrote {OUTPUT_DIR / 'dataset_role_stats.csv'}")
    print(f"wrote {OUTPUT_DIR / 'dataset_stats.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
