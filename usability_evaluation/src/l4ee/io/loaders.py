"""Input adapters for gold, prediction, and schema sources."""

from __future__ import annotations

import json
from typing import Any, Iterable

from l4ee.core.config import DatasetConfig, ExperimentConfig, PredictionSourceConfig
from l4ee.core.models import (
    DatasetSchema,
    NormalizedArgument,
    NormalizedDocument,
    NormalizedEvent,
    NormalizedPrediction,
    Span,
)
from l4ee.io.files import extract_first_json_object, iter_jsonl, load_json


JsonDict = dict[str, Any]


def _normalize_argument_payload(argument: JsonDict, schema: DatasetSchema) -> NormalizedArgument:
    value = argument.get("value") or argument.get("text") or ""
    span = Span.from_raw(argument)
    original_role = str(argument.get("role", ""))
    canonical_role = schema.canonicalize_role(original_role)
    return NormalizedArgument(
        role=canonical_role,
        value=str(value),
        start=span.start if span else None,
        end=span.end if span else None,
        original_role=original_role,
        canonical_role=canonical_role,
        meta={},
    )


def _normalize_event_payload(event: JsonDict, schema: DatasetSchema) -> NormalizedEvent:
    original_event_type = str(event.get("event_type", ""))
    canonical_event_type = schema.canonicalize_event_type(original_event_type)
    trigger = Span.from_raw(event.get("trigger"))
    arguments = [
        _normalize_argument_payload(argument, schema)
        for argument in event.get("arguments", []) or []
        if isinstance(argument, dict)
    ]
    return NormalizedEvent(
        event_type=canonical_event_type,
        arguments=arguments,
        trigger=trigger,
        event_id=event.get("event_id"),
        original_event_type=original_event_type,
        canonical_event_type=canonical_event_type,
        meta={},
    )


def load_dataset_schema(config: ExperimentConfig, dataset_config: DatasetConfig) -> DatasetSchema:
    """Load schema from file or from an embedded prompt."""

    if dataset_config.schema.source == "file":
        path = config.resolve_path(dataset_config.schema.path)
        if path is None:
            raise FileNotFoundError(f"No schema path configured for {dataset_config.dataset_name}")
        payload = load_json(path)
    elif dataset_config.schema.source == "embedded_prompt":
        path = config.resolve_path(dataset_config.schema.path)
        if path is None:
            raise FileNotFoundError(f"No schema prompt source configured for {dataset_config.dataset_name}")
        first_record = next(iter_jsonl(path))
        prompt = str(first_record.get("prompt") or "")
        payload = json.loads(extract_first_json_object(prompt))
    else:
        raise ValueError(f"Unsupported schema source: {dataset_config.schema.source}")

    if not isinstance(payload, dict):
        raise ValueError(f"Invalid schema payload for {dataset_config.dataset_name}")

    return DatasetSchema.from_payload(
        payload,
        dataset_name=dataset_config.dataset_name,
        canonical_event_type_map=dataset_config.canonical_event_type_map,
        canonical_role_map=dataset_config.canonical_role_map,
        alias_rules=dataset_config.alias_rules,
    )


def _normalize_gold_document(record: JsonDict, dataset_name: str, schema: DatasetSchema) -> NormalizedDocument:
    events = [
        _normalize_event_payload(event, schema)
        for event in record.get("events", []) or []
        if isinstance(event, dict)
    ]
    text = str(record.get("text") or "")
    meta = dict(record.get("meta") or {})
    meta.setdefault("char_len", len(text))
    meta.setdefault("token_len", len(text.split()))
    return NormalizedDocument(
        doc_id=str(record["doc_id"]),
        dataset=dataset_name,
        split=str(record.get("split", "test")),
        text=text,
        events=events,
        meta=meta,
    )


def load_gold_documents(
    config: ExperimentConfig,
    dataset_config: DatasetConfig,
    schema: DatasetSchema,
) -> list[NormalizedDocument]:
    """Load gold data from a file or embedded references inside prediction records."""

    if dataset_config.gold.source == "file":
        path = config.resolve_path(dataset_config.gold.path)
        if path is None:
            raise FileNotFoundError(f"No gold path configured for {dataset_config.dataset_name}")
        payload = load_json(path)
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict) and isinstance(payload.get("docs"), list):
            records = payload["docs"]
        else:
            raise ValueError(f"Unsupported gold payload format: {path}")
    elif dataset_config.gold.source == "embedded_reference":
        path = config.resolve_path(dataset_config.gold.path)
        if path is None:
            raise FileNotFoundError(f"No embedded reference source for {dataset_config.dataset_name}")
        deduped: dict[str, JsonDict] = {}
        for row in iter_jsonl(path):
            doc_id = str(row["doc_id"])
            if doc_id in deduped:
                continue
            deduped[doc_id] = {
                "doc_id": doc_id,
                "text": row.get("text", ""),
                "events": row.get("reference", []),
                "split": "test",
                "meta": {"source": "embedded_reference"},
            }
        records = list(deduped.values())
    else:
        raise ValueError(f"Unsupported gold source: {dataset_config.gold.source}")

    documents = [
        _normalize_gold_document(record, dataset_config.dataset_name, schema)
        for record in records
        if isinstance(record, dict)
    ]
    documents.sort(key=lambda item: item.doc_id)
    return documents


def _iter_prediction_rows(path, source_format: str) -> Iterable[JsonDict]:
    if source_format == "jsonl_embedded":
        yield from iter_jsonl(path)
        return
    if source_format == "json_container":
        payload = load_json(path)
        if not isinstance(payload, dict):
            raise ValueError(f"Prediction container must be a JSON object: {path}")
        rows = payload.get("predictions", [])
        if not isinstance(rows, list):
            raise ValueError(f"'predictions' must be a list: {path}")
        for index, row in enumerate(rows, start=1):
            if isinstance(row, dict):
                row["_line_no"] = index
                yield row
        return
    raise ValueError(f"Unsupported prediction format: {source_format}")


def load_predictions(
    config: ExperimentConfig,
    dataset_config: DatasetConfig,
    prediction_source: PredictionSourceConfig,
) -> list[NormalizedPrediction]:
    """Load prediction records from configured sources."""

    path = config.resolve_path(prediction_source.path)
    if path is None:
        raise FileNotFoundError(f"Prediction path not configured for {dataset_config.dataset_name}")

    predictions: list[NormalizedPrediction] = []
    for row in _iter_prediction_rows(path, prediction_source.format):
        raw_output = row.get("prediction")
        if isinstance(raw_output, (dict, list)):
            raw_output = json.dumps(raw_output, ensure_ascii=False)
        normalized = NormalizedPrediction(
            doc_id=str(row["doc_id"]),
            dataset=str(row.get("dataset", dataset_config.dataset_name)),
            model=prediction_source.model,
            method=prediction_source.method,
            run_id=prediction_source.run_id,
            raw_output=str(raw_output or ""),
            text=str(row.get("text") or ""),
            prompt=str(row.get("prompt") or ""),
            parsed_output=None,
            generation_meta=dict(prediction_source.generation_meta),
            source_path=str(path),
            source_format=prediction_source.format,
            line_no=row.get("_line_no"),
            meta={},
        )
        predictions.append(normalized)

    predictions.sort(key=lambda item: item.doc_id)
    return predictions
