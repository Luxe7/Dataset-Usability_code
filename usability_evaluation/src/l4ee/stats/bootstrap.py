"""Small statistical helpers implemented with the standard library."""

from __future__ import annotations

import math
import random
from typing import Any


JsonDict = dict[str, Any]


def precision_recall_f1(tp: int, fp: int, fn: int) -> JsonDict:
    """Compute precision / recall / F1 from counts."""

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def percentile(values: list[float], ratio: float) -> float:
    """Compute a percentile without external dependencies."""

    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * ratio))))
    return ordered[index]


def summarize_distribution(values: list[float]) -> JsonDict:
    """Return mean / std / median / p90 for a numeric list."""

    if not values:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "p90": 0.0}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {
        "mean": mean,
        "std": math.sqrt(variance),
        "median": percentile(values, 0.5),
        "p90": percentile(values, 0.9),
    }


def bootstrap_micro_f1(
    rows: list[JsonDict],
    tp_key: str,
    fp_key: str,
    fn_key: str,
    samples: int,
    seed: int,
) -> JsonDict:
    """Bootstrap a micro-F1 metric from per-document count rows."""

    if not rows:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    rng = random.Random(seed)
    scores: list[float] = []
    for _ in range(samples):
        sampled = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
        tp = sum(int(row.get(tp_key, 0)) for row in sampled)
        fp = sum(int(row.get(fp_key, 0)) for row in sampled)
        fn = sum(int(row.get(fn_key, 0)) for row in sampled)
        scores.append(precision_recall_f1(tp, fp, fn)["f1"])
    summary = summarize_distribution(scores)
    summary["ci_low"] = percentile(scores, 0.025)
    summary["ci_high"] = percentile(scores, 0.975)
    return summary


def paired_bootstrap_difference(
    rows_a: list[JsonDict],
    rows_b: list[JsonDict],
    tp_key: str,
    fp_key: str,
    fn_key: str,
    samples: int,
    seed: int,
) -> JsonDict:
    """Bootstrap the difference in micro-F1 between two systems."""

    if not rows_a or not rows_b or len(rows_a) != len(rows_b):
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(samples):
        indices = [rng.randrange(len(rows_a)) for _ in range(len(rows_a))]
        sample_a = [rows_a[index] for index in indices]
        sample_b = [rows_b[index] for index in indices]
        metrics_a = precision_recall_f1(
            sum(int(row.get(tp_key, 0)) for row in sample_a),
            sum(int(row.get(fp_key, 0)) for row in sample_a),
            sum(int(row.get(fn_key, 0)) for row in sample_a),
        )
        metrics_b = precision_recall_f1(
            sum(int(row.get(tp_key, 0)) for row in sample_b),
            sum(int(row.get(fp_key, 0)) for row in sample_b),
            sum(int(row.get(fn_key, 0)) for row in sample_b),
        )
        diffs.append(metrics_a["f1"] - metrics_b["f1"])

    positive = sum(1 for value in diffs if value >= 0.0)
    negative = len(diffs) - positive
    return {
        "mean_diff": sum(diffs) / len(diffs),
        "ci_low": percentile(diffs, 0.025),
        "ci_high": percentile(diffs, 0.975),
        "p_value": 2 * min(positive / len(diffs), negative / len(diffs)),
    }
