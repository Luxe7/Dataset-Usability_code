"""Shared data models for the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


JsonDict = dict[str, Any]


@dataclass(slots=True)
class Span:
    """A text span with optional offsets."""

    text: str | None = None
    start: int | None = None
    end: int | None = None

    @classmethod
    def from_raw(cls, payload: Any) -> "Span | None":
        if payload is None:
            return None
        if isinstance(payload, str):
            return cls(text=payload)
        if not isinstance(payload, dict):
            return None
        text = payload.get("text") or payload.get("value")
        offset = payload.get("offset")
        char_span = payload.get("char_span")
        start = payload.get("start")
        end = payload.get("end")
        if isinstance(offset, list) and len(offset) == 2:
            start, end = offset
        elif isinstance(char_span, list) and len(char_span) == 2:
            start, end = char_span
        return cls(text=text, start=start, end=end)

    def to_dict(self) -> JsonDict:
        data: JsonDict = {"text": self.text}
        if self.start is not None:
            data["start"] = self.start
        if self.end is not None:
            data["end"] = self.end
        return data


@dataclass(slots=True)
class NormalizedArgument:
    """Canonical argument representation."""

    role: str
    value: str
    start: int | None = None
    end: int | None = None
    original_role: str | None = None
    canonical_role: str | None = None
    meta: JsonDict = field(default_factory=dict)

    @classmethod
    def from_raw(cls, payload: JsonDict) -> "NormalizedArgument":
        span = Span.from_raw(payload)
        value = payload.get("value") or payload.get("text") or ""
        return cls(
            role=str(payload.get("role", "")),
            value=str(value),
            start=span.start if span else None,
            end=span.end if span else None,
            original_role=payload.get("original_role"),
            canonical_role=payload.get("canonical_role"),
            meta=dict(payload.get("meta") or {}),
        )

    def to_dict(self) -> JsonDict:
        data: JsonDict = {
            "role": self.role,
            "value": self.value,
            "original_role": self.original_role or self.role,
            "canonical_role": self.canonical_role or self.role,
        }
        if self.start is not None:
            data["start"] = self.start
        if self.end is not None:
            data["end"] = self.end
        if self.meta:
            data["meta"] = self.meta
        return data


@dataclass(slots=True)
class NormalizedEvent:
    """Canonical event representation."""

    event_type: str
    arguments: list[NormalizedArgument]
    trigger: Span | None = None
    event_id: str | None = None
    original_event_type: str | None = None
    canonical_event_type: str | None = None
    meta: JsonDict = field(default_factory=dict)

    @classmethod
    def from_raw(cls, payload: JsonDict) -> "NormalizedEvent":
        arguments = [
            NormalizedArgument.from_raw(argument)
            for argument in payload.get("arguments", []) or []
            if isinstance(argument, dict)
        ]
        return cls(
            event_type=str(payload.get("event_type", "")),
            arguments=arguments,
            trigger=Span.from_raw(payload.get("trigger")),
            event_id=payload.get("event_id"),
            original_event_type=payload.get("original_event_type"),
            canonical_event_type=payload.get("canonical_event_type"),
            meta=dict(payload.get("meta") or {}),
        )

    def to_dict(self) -> JsonDict:
        data: JsonDict = {
            "event_type": self.event_type,
            "original_event_type": self.original_event_type or self.event_type,
            "canonical_event_type": self.canonical_event_type or self.event_type,
            "arguments": [argument.to_dict() for argument in self.arguments],
        }
        if self.event_id:
            data["event_id"] = self.event_id
        if self.trigger:
            data["trigger"] = self.trigger.to_dict()
        if self.meta:
            data["meta"] = self.meta
        return data


@dataclass(slots=True)
class NormalizedDocument:
    """Canonical gold document representation."""

    doc_id: str
    dataset: str
    text: str
    events: list[NormalizedEvent]
    split: str = "test"
    meta: JsonDict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: JsonDict) -> "NormalizedDocument":
        return cls(
            doc_id=str(payload["doc_id"]),
            dataset=str(payload["dataset"]),
            text=str(payload.get("text") or ""),
            events=[
                NormalizedEvent.from_raw(event)
                for event in payload.get("events", []) or []
                if isinstance(event, dict)
            ],
            split=str(payload.get("split", "test")),
            meta=dict(payload.get("meta") or {}),
        )

    def to_dict(self) -> JsonDict:
        return {
            "doc_id": self.doc_id,
            "dataset": self.dataset,
            "split": self.split,
            "text": self.text,
            "events": [event.to_dict() for event in self.events],
            "meta": self.meta,
        }


@dataclass(slots=True)
class NormalizedPrediction:
    """Canonical prediction record representation."""

    doc_id: str
    dataset: str
    model: str
    method: str
    run_id: str
    raw_output: str
    text: str = ""
    prompt: str = ""
    parsed_output: JsonDict | None = None
    generation_meta: JsonDict = field(default_factory=dict)
    source_path: str = ""
    source_format: str = ""
    line_no: int | None = None
    meta: JsonDict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: JsonDict) -> "NormalizedPrediction":
        return cls(
            doc_id=str(payload["doc_id"]),
            dataset=str(payload["dataset"]),
            model=str(payload["model"]),
            method=str(payload["method"]),
            run_id=str(payload["run_id"]),
            raw_output=str(payload.get("raw_output") or ""),
            text=str(payload.get("text") or ""),
            prompt=str(payload.get("prompt") or ""),
            parsed_output=payload.get("parsed_output"),
            generation_meta=dict(payload.get("generation_meta") or {}),
            source_path=str(payload.get("source_path") or ""),
            source_format=str(payload.get("source_format") or ""),
            line_no=payload.get("line_no"),
            meta=dict(payload.get("meta") or {}),
        )

    def to_dict(self) -> JsonDict:
        return {
            "doc_id": self.doc_id,
            "dataset": self.dataset,
            "model": self.model,
            "method": self.method,
            "run_id": self.run_id,
            "raw_output": self.raw_output,
            "text": self.text,
            "prompt": self.prompt,
            "parsed_output": self.parsed_output,
            "generation_meta": self.generation_meta,
            "source_path": self.source_path,
            "source_format": self.source_format,
            "line_no": self.line_no,
            "meta": self.meta,
        }


@dataclass(slots=True)
class DatasetSchema:
    """Dataset schema with canonicalization helpers."""

    dataset_name: str
    version: str = "v1"
    language: str = ""
    event_types: list[str] = field(default_factory=list)
    roles_by_type: dict[str, list[str]] = field(default_factory=dict)
    core_roles_by_type: dict[str, list[str]] = field(default_factory=dict)
    required_roles_by_type: dict[str, list[str]] = field(default_factory=dict)
    optional_roles_by_type: dict[str, list[str]] = field(default_factory=dict)
    canonical_event_type_map: dict[str, str] = field(default_factory=dict)
    canonical_role_map: dict[str, str] = field(default_factory=dict)
    alias_rules: JsonDict = field(default_factory=dict)
    meta: JsonDict = field(default_factory=dict)

    @classmethod
    def from_payload(
        cls,
        payload: JsonDict,
        dataset_name: str,
        canonical_event_type_map: JsonDict | None = None,
        canonical_role_map: JsonDict | None = None,
        alias_rules: JsonDict | None = None,
    ) -> "DatasetSchema":
        raw_event_types = payload.get("event_types") or {}
        roles_by_type: dict[str, list[str]] = {}
        core_roles_by_type: dict[str, list[str]] = {}
        required_roles_by_type: dict[str, list[str]] = {}
        optional_roles_by_type: dict[str, list[str]] = {}

        if isinstance(raw_event_types, dict):
            event_types = list(raw_event_types.keys())
            for event_type, spec in raw_event_types.items():
                if isinstance(spec, dict):
                    roles = list(spec.get("roles", []) or [])
                    core_roles = list(spec.get("core_roles", []) or [])
                    required = list(spec.get("required", core_roles) or [])
                    optional = list(spec.get("optional", [role for role in roles if role not in required]) or [])
                else:
                    roles = []
                    core_roles = []
                    required = []
                    optional = []
                roles_by_type[event_type] = roles
                core_roles_by_type[event_type] = core_roles
                required_roles_by_type[event_type] = required
                optional_roles_by_type[event_type] = optional
        else:
            event_types = list(raw_event_types or [])
            roles_config = payload.get("roles") or {}
            core_roles_config = payload.get("core_roles") or {}
            for event_type in event_types:
                role_spec = roles_config.get(event_type, {})
                if isinstance(role_spec, dict):
                    required = list(role_spec.get("required", []) or [])
                    optional = list(role_spec.get("optional", []) or [])
                    roles = required + [role for role in optional if role not in required]
                else:
                    roles = list(role_spec or [])
                    required = list(core_roles_config.get(event_type, []) or [])
                    optional = [role for role in roles if role not in required]
                roles_by_type[event_type] = roles
                core_roles = list(core_roles_config.get(event_type, required) or [])
                core_roles_by_type[event_type] = core_roles
                required_roles_by_type[event_type] = required or core_roles
                optional_roles_by_type[event_type] = optional

        merged_event_map = {
            key: value for key, value in payload.get("canonical_event_type_map", {}).items()
        }
        merged_event_map.update(dict(canonical_event_type_map or {}))
        merged_role_map = {
            key: value for key, value in payload.get("canonical_role_map", {}).items()
        }
        merged_role_map.update(dict(canonical_role_map or {}))

        merged_alias_rules = dict(payload.get("alias_rules") or {})
        merged_alias_rules.update(dict(alias_rules or {}))

        return cls(
            dataset_name=payload.get("dataset_name", dataset_name),
            version=str(payload.get("version", "v1")),
            language=str(payload.get("language", payload.get("meta", {}).get("language", ""))),
            event_types=event_types,
            roles_by_type=roles_by_type,
            core_roles_by_type=core_roles_by_type,
            required_roles_by_type=required_roles_by_type,
            optional_roles_by_type=optional_roles_by_type,
            canonical_event_type_map=merged_event_map,
            canonical_role_map=merged_role_map,
            alias_rules=merged_alias_rules,
            meta=dict(payload.get("stats") or payload.get("meta") or {}),
        )

    def to_dict(self) -> JsonDict:
        return {
            "dataset_name": self.dataset_name,
            "version": self.version,
            "language": self.language,
            "event_types": self.event_types,
            "roles_by_type": self.roles_by_type,
            "core_roles_by_type": self.core_roles_by_type,
            "required_roles_by_type": self.required_roles_by_type,
            "optional_roles_by_type": self.optional_roles_by_type,
            "canonical_event_type_map": self.canonical_event_type_map,
            "canonical_role_map": self.canonical_role_map,
            "alias_rules": self.alias_rules,
            "meta": self.meta,
        }

    def canonicalize_event_type(self, value: str) -> str:
        normalized = value.strip()
        return self.canonical_event_type_map.get(normalized, normalized)

    def canonicalize_role(self, value: str) -> str:
        normalized = value.strip()
        return self.canonical_role_map.get(normalized, normalized)

    def allowed_roles(self, event_type: str) -> list[str]:
        return self.roles_by_type.get(event_type, [])

    def all_roles(self) -> list[str]:
        roles: set[str] = set()
        for values in self.roles_by_type.values():
            roles.update(values)
        return sorted(roles)

    def required_roles(self, event_type: str) -> list[str]:
        return self.required_roles_by_type.get(event_type, self.core_roles_by_type.get(event_type, []))

    def core_roles(self, event_type: str) -> list[str]:
        return self.core_roles_by_type.get(event_type, [])


def dataclass_to_dict(value: Any) -> Any:
    """Convert nested dataclasses to plain Python objects."""

    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, list):
        return [dataclass_to_dict(item) for item in value]
    if isinstance(value, dict):
        return {key: dataclass_to_dict(item) for key, item in value.items()}
    return value
