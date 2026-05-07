"""Configurable error-driven engineering usability scoring."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from l4ee.issues.registry import DEFAULT_ISSUE_LEVELS, sorted_counter


JsonDict = dict[str, Any]

DEFAULT_INTERPOLATION_POINTS: list[tuple[float, float]] = [
    (0.0, 0.0),
    (1.0, 0.05),
    (2.0, 0.18),
    (3.0, 0.45),
    (4.0, 0.80),
]


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _normalize_points(points: list[list[float]] | list[tuple[float, float]] | None) -> list[tuple[float, float]]:
    raw_points = points or DEFAULT_INTERPOLATION_POINTS
    normalized: list[tuple[float, float]] = []
    for item in raw_points:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        x = float(item[0])
        y = _clamp(float(item[1]), 0.0, 1.0)
        normalized.append((x, y))
    if not normalized:
        normalized = list(DEFAULT_INTERPOLATION_POINTS)
    normalized.sort(key=lambda item: item[0])
    return normalized


def linear_interpolate(x: float, points: list[tuple[float, float]]) -> float:
    """Piecewise-linear interpolation on sorted control points."""

    if not points:
        return 0.0
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for index in range(1, len(points)):
        left_x, left_y = points[index - 1]
        right_x, right_y = points[index]
        if left_x <= x <= right_x:
            if right_x == left_x:
                return right_y
            ratio = (x - left_x) / (right_x - left_x)
            return left_y + ratio * (right_y - left_y)
    return points[-1][1]


@dataclass(slots=True)
class ErrorDrivenUsabilityScorer:
    """Turn unified issue codes into a bounded engineering usability score."""

    enabled: bool = True
    score_scale: float = 100.0
    unusable_threshold: float = 60.0
    default_error_level: float = 2.0
    count_cap: float = 3.0
    interpolation_points: list[tuple[float, float]] = None  # type: ignore[assignment]
    error_code_levels: dict[str, float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.score_scale = max(1.0, float(self.score_scale))
        self.unusable_threshold = _clamp(float(self.unusable_threshold), 0.0, self.score_scale)
        self.default_error_level = _clamp(float(self.default_error_level), 0.0, 4.0)
        self.count_cap = max(1.0, float(self.count_cap))
        self.interpolation_points = _normalize_points(self.interpolation_points)
        merged_levels = dict(DEFAULT_ISSUE_LEVELS)
        merged_levels.update({str(key): float(value) for key, value in (self.error_code_levels or {}).items()})
        self.error_code_levels = {key: _clamp(value, 0.0, 4.0) for key, value in merged_levels.items()}

    @classmethod
    def from_config(cls, payload: JsonDict | None) -> "ErrorDrivenUsabilityScorer":
        payload = payload or {}
        return cls(
            enabled=bool(payload.get("enabled", True)),
            score_scale=float(payload.get("score_scale", 100.0)),
            unusable_threshold=float(payload.get("unusable_threshold", 60.0)),
            default_error_level=float(payload.get("default_error_level", 2.0)),
            count_cap=float(payload.get("count_cap", 3.0)),
            interpolation_points=payload.get("interpolation_points"),
            error_code_levels=dict(payload.get("error_code_levels") or {}),
        )

    def score_issue_counts(self, issue_counts: JsonDict | Counter[str] | None) -> JsonDict:
        """Score one document from issue-code counts."""

        normalized_counts = Counter({str(code): int(count) for code, count in dict(issue_counts or {}).items() if str(code).strip() and int(count) > 0})
        normalized_codes = sorted(normalized_counts)
        if (not self.enabled) or (not normalized_counts):
            score = self.score_scale
            return {
                "engineering_usability_score": score,
                "engineering_usability_penalty": 0.0,
                "engineering_usability_max_level": 0.0,
                "engineering_usability_error_count": 0,
                "engineering_usability_unusable": score < self.unusable_threshold,
                "engineering_usability_error_codes": normalized_codes,
                "engineering_usability_error_code_counts": {},
                "engineering_usability_components": [],
            }

        combined_keep_prob = 1.0
        components: list[JsonDict] = []
        max_level = 0.0
        total_count = 0
        for code in normalized_codes:
            count = int(normalized_counts[code])
            total_count += count
            level = self.error_code_levels.get(code, self.default_error_level)
            base_penalty = _clamp(linear_interpolate(level, self.interpolation_points), 0.0, 1.0)
            effective_count = min(float(count), self.count_cap)
            penalty = _clamp(1.0 - ((1.0 - base_penalty) ** effective_count), 0.0, 1.0)
            combined_keep_prob *= (1.0 - penalty)
            max_level = max(max_level, level)
            components.append(
                {
                    "error_code": code,
                    "count": count,
                    "effective_count": effective_count,
                    "level": level,
                    "base_penalty": base_penalty,
                    "penalty": penalty,
                }
            )

        combined_penalty = _clamp(1.0 - combined_keep_prob, 0.0, 1.0)
        score = round(self.score_scale * (1.0 - combined_penalty), 6)
        return {
            "engineering_usability_score": score,
            "engineering_usability_penalty": combined_penalty,
            "engineering_usability_max_level": max_level,
            "engineering_usability_error_count": total_count,
            "engineering_usability_unusable": score < self.unusable_threshold,
            "engineering_usability_error_codes": normalized_codes,
            "engineering_usability_error_code_counts": sorted_counter(normalized_counts),
            "engineering_usability_components": components,
        }

    def score_codes(self, error_codes: list[str] | tuple[str, ...] | set[str] | None) -> JsonDict:
        """Backward-compatible wrapper for callers passing repeated issue-code lists."""

        counts = Counter(str(code) for code in (error_codes or []) if str(code).strip())
        return self.score_issue_counts(counts)
