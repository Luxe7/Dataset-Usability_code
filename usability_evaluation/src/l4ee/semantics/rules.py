"""Rule-based value normalization used by matching and dedup."""

from __future__ import annotations

import re
import string

from l4ee.core.models import DatasetSchema


_WHITESPACE_RE = re.compile(r"\s+")
_NUMBER_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")


def normalize_text(value: str, schema: DatasetSchema | None = None) -> str:
    """Apply lightweight deterministic normalization to argument values."""

    result = value or ""
    rules = schema.alias_rules if schema else {}
    result = result.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    if rules.get("number_normalization", True):
        result = _NUMBER_COMMA_RE.sub("", result)
    if rules.get("whitespace_normalization", True):
        result = _WHITESPACE_RE.sub(" ", result).strip()
    if rules.get("punctuation_normalization", True):
        result = result.strip(string.punctuation + " ")
    if rules.get("casefold", False):
        result = result.casefold()
    return result
