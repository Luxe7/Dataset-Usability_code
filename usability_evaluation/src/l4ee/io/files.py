"""I/O helpers used throughout the pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Iterator


JsonDict = dict[str, Any]

_ENCODINGS = ("utf-8", "utf-8-sig", "gb18030")


def load_text(path: str | Path) -> str:
    """Load text using a small encoding fallback list."""

    path = Path(path)
    errors: list[Exception] = []
    for encoding in _ENCODINGS:
        try:
            return path.read_text(encoding=encoding)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)
    raise RuntimeError(f"Unable to read {path} with known encodings: {errors}")


def load_json(path: str | Path) -> Any:
    """Load JSON from a file."""

    return json.loads(load_text(path))


def load_structured_file(path: str | Path) -> Any:
    """Load a JSON-compatible structured file."""

    return json.loads(load_text(path))


def iter_jsonl(path: str | Path) -> Iterator[JsonDict]:
    """Iterate over JSONL rows."""

    text = load_text(path)
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            payload["_line_no"] = line_number
        yield payload


def write_json(path: str | Path, payload: Any) -> Path:
    """Write JSON with stable formatting."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return path


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> Path:
    """Write rows to JSONL."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    return path


def write_csv(path: str | Path, rows: list[JsonDict], fieldnames: list[str] | None = None) -> Path:
    """Write CSV rows with deterministic column ordering."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        fieldnames = fieldnames or []
    elif fieldnames is None:
        discovered: set[str] = set()
        for row in rows:
            discovered.update(row.keys())
        fieldnames = sorted(discovered)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or [])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames or []})
    return path


def write_tex_table(path: str | Path, rows: list[JsonDict], columns: list[str]) -> Path:
    """Write a simple LaTeX tabular export."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    column_spec = "l" * len(columns)
    lines = [
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\hline",
        " & ".join(columns) + " \\\\",
        "\\hline",
    ]
    for row in rows:
        values = [str(row.get(column, "")).replace("_", "\\_") for column in columns]
        lines.append(" & ".join(values) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def extract_first_json_object(text: str) -> str:
    """Extract the first balanced JSON object from text."""

    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object start found.")

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise ValueError("Unbalanced JSON object in text.")
