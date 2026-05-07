"""Summarize the relationship between EAE F1 and engineering usability."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
EXPERIMENTS = [
    "eval_e1_0shot_fewshot",
    "eval_e2_schema_e",
    "eval_e3_code4struct",
    "eval_e4_randomshot",
]


@dataclass
class ResultRow:
    experiment: str
    dataset: str
    method: str
    repair_level: int
    eae_f1: float
    usability: float
    unusable_rate: float
    schema_ok_rate: float
    severe_error_rate: float
    docs: int

    @property
    def label(self) -> str:
        return f"{self.dataset}/{self.method}"


def to_float(value: str, default: float = 0.0) -> float:
    try:
        if value == "":
            return default
        number = float(value)
        if math.isfinite(number):
            return number
    except ValueError:
        pass
    return default


def to_int(value: str, default: int = 0) -> int:
    try:
        return int(float(value))
    except ValueError:
        return default


def load_rows() -> list[ResultRow]:
    rows: list[ResultRow] = []
    for experiment in EXPERIMENTS:
        path = OUTPUTS / experiment / "reports" / "main_results.csv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            for item in csv.DictReader(handle):
                docs = to_int(item["docs"])
                if docs <= 0:
                    continue
                rows.append(
                    ResultRow(
                        experiment=experiment,
                        dataset=item["dataset"],
                        method=item["method"],
                        repair_level=to_int(item["repair_level"]),
                        eae_f1=to_float(item["eae_triplet_f1"]),
                        usability=to_float(item["engineering_usability_score_mean"]),
                        unusable_rate=to_float(item["engineering_unusable_rate"]),
                        schema_ok_rate=to_float(item["schema_ok_rate"]),
                        severe_error_rate=to_float(item["severe_error_rate"]),
                        docs=docs,
                    )
                )
    return rows


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def average_ranks(values: list[float], higher_is_better: bool = True) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1], reverse=higher_is_better)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    x_mean = mean(xs)
    y_mean = mean(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    x_den = math.sqrt(sum((x - x_mean) ** 2 for x in xs))
    y_den = math.sqrt(sum((y - y_mean) ** 2 for y in ys))
    if x_den == 0 or y_den == 0:
        return 0.0
    return numerator / (x_den * y_den)


def pairwise_inversions(rows: list[ResultRow]) -> tuple[int, int]:
    inversions = 0
    comparable = 0
    for left_index, left in enumerate(rows):
        for right in rows[left_index + 1 :]:
            f1_delta = left.eae_f1 - right.eae_f1
            usability_delta = left.usability - right.usability
            if f1_delta == 0 or usability_delta == 0:
                continue
            comparable += 1
            if f1_delta * usability_delta < 0:
                inversions += 1
    return inversions, comparable


def strongest_reversal(rows: list[ResultRow]) -> tuple[ResultRow | None, ResultRow | None, float]:
    best: tuple[ResultRow | None, ResultRow | None, float] = (None, None, 0.0)
    for left in rows:
        for right in rows:
            if left is right:
                continue
            f1_gain = left.eae_f1 - right.eae_f1
            usability_loss = right.usability - left.usability
            if f1_gain <= 0 or usability_loss <= 0:
                continue
            score = f1_gain * usability_loss
            if score > best[2]:
                best = (left, right, score)
    return best


def summarize_group(experiment: str, level: int, rows: list[ResultRow]) -> dict[str, object]:
    f1_values = [row.eae_f1 for row in rows]
    usability_values = [row.usability for row in rows]
    f1_ranks = average_ranks(f1_values)
    usability_ranks = average_ranks(usability_values)
    gaps = [abs(left - right) for left, right in zip(f1_ranks, usability_ranks)]
    inversions, comparable = pairwise_inversions(rows)
    top_gap_index = max(range(len(rows)), key=lambda index: gaps[index]) if rows else 0
    high_f1_low_usability = [
        row for row in rows if row.eae_f1 >= mean(f1_values) and row.usability < 60.0
    ]
    stronger, safer, _ = strongest_reversal(rows)
    return {
        "experiment": experiment,
        "repair_level": level,
        "rows": len(rows),
        "mean_eae_triplet_f1": mean(f1_values),
        "mean_engineering_usability": mean(usability_values),
        "mean_doc_unusable_rate": mean([row.unusable_rate for row in rows]),
        "spearman_rank_corr": pearson(f1_ranks, usability_ranks),
        "mean_abs_rank_gap": mean(gaps),
        "pairwise_inversions": inversions,
        "comparable_pairs": comparable,
        "inversion_rate": (inversions / comparable) if comparable else 0.0,
        "high_f1_low_usability_count": len(high_f1_low_usability),
        "max_rank_gap_item": rows[top_gap_index].label if rows else "",
        "max_rank_gap": gaps[top_gap_index] if rows else 0.0,
        "stronger_f1_lower_usability": stronger.label if stronger else "",
        "stronger_f1": stronger.eae_f1 if stronger else 0.0,
        "stronger_usability": stronger.usability if stronger else 0.0,
        "safer_lower_f1": safer.label if safer else "",
        "safer_f1": safer.eae_f1 if safer else 0.0,
        "safer_usability": safer.usability if safer else 0.0,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(path: Path, summaries: list[dict[str, object]], rows: list[ResultRow]) -> None:
    level4 = [item for item in summaries if item["repair_level"] == 4]
    lines = [
        "# Eval F1 vs Engineering Usability",
        "",
        "## Summary",
        "",
        "| experiment | rows | mean EAE F1 | mean usability | Spearman | mean rank gap | inversion rate | high-F1 low-usability |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in level4:
        lines.append(
            "| {experiment} | {rows} | {f1} | {usability} | {spearman} | {gap} | {inv} | {count} |".format(
                experiment=item["experiment"],
                rows=item["rows"],
                f1=fmt(item["mean_eae_triplet_f1"]),
                usability=fmt(item["mean_engineering_usability"]),
                spearman=fmt(item["spearman_rank_corr"]),
                gap=fmt(item["mean_abs_rank_gap"]),
                inv=fmt(item["inversion_rate"]),
                count=item["high_f1_low_usability_count"],
            )
        )

    lines.extend(
        [
            "",
            "## Strongest Rank Reversal Examples",
            "",
            "| experiment | higher-F1 item | F1 | usability | lower-F1 but safer item | F1 | usability |",
            "| --- | --- | ---: | ---: | --- | ---: | ---: |",
        ]
    )
    for item in level4:
        lines.append(
            "| {experiment} | {stronger} | {stronger_f1} | {stronger_u} | {safer} | {safer_f1} | {safer_u} |".format(
                experiment=item["experiment"],
                stronger=item["stronger_f1_lower_usability"],
                stronger_f1=fmt(item["stronger_f1"]),
                stronger_u=fmt(item["stronger_usability"], 2),
                safer=item["safer_lower_f1"],
                safer_f1=fmt(item["safer_f1"]),
                safer_u=fmt(item["safer_usability"], 2),
            )
        )

    bad = sorted(
        [row for row in rows if row.repair_level == 4 and row.usability < 60.0],
        key=lambda row: (-row.eae_f1, row.usability),
    )[:12]
    lines.extend(
        [
            "",
            "## High F1 But Low Usability Rows",
            "",
            "| experiment | dataset/method | EAE F1 | usability | schema ok | severe error | docs |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in bad:
        lines.append(
            f"| {row.experiment} | {row.label} | {row.eae_f1:.4f} | {row.usability:.2f} | {row.schema_ok_rate:.4f} | {row.severe_error_rate:.4f} | {row.docs} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The conclusion still holds when pairwise inversions are non-zero and high-F1 rows can have very low engineering usability.",
            "- EAE F1 and engineering usability are related but not interchangeable: F1 measures extraction hits, while usability penalizes structural, grounding, hallucination, duplicate, and severe downstream-risk errors.",
            "- Level 4 repair changes F1 only slightly in these runs, so the observed rank differences are mostly residual output behavior rather than deterministic repair effects.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    rows = load_rows()
    summaries: list[dict[str, object]] = []
    for experiment in EXPERIMENTS:
        for level in (0, 4):
            group = [
                row
                for row in rows
                if row.experiment == experiment and row.repair_level == level
            ]
            summaries.append(summarize_group(experiment, level, group))
    write_csv(OUTPUTS / "eval_relation_summary.csv", summaries)
    write_markdown(OUTPUTS / "eval_relation_summary.md", summaries, rows)
    print(f"wrote {OUTPUTS / 'eval_relation_summary.csv'}")
    print(f"wrote {OUTPUTS / 'eval_relation_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
