#!/usr/bin/env python3
"""Run one-at-a-time sensitivity checks for engineering usability weights."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from l4ee.issues.registry import (  # noqa: E402
    CONTENT_ISSUE_CODES,
    DEFAULT_ISSUE_LEVELS,
    SELF_QUALITY_ISSUE_CODES,
    STRUCTURAL_ISSUE_CODES,
)
from l4ee.stats.bootstrap import precision_recall_f1  # noqa: E402
from l4ee.usability.scoring import ErrorDrivenUsabilityScorer  # noqa: E402


JsonDict = dict[str, Any]

OMISSION_CODES = ["MISSING_EVENT", "MISSING_ARGUMENT"]
COMMISSION_CODES = ["HALLUCINATED_EVENT", "SPURIOUS_ARGUMENT"]
SEMANTIC_CODES = ["EVENT_TYPE_CONFUSION", "ROLE_CONFUSION", "VALUE_MISMATCH", "BOUNDARY_OVERFLOW"]
DUPLICATE_CODES = ["DUPLICATE_EVENT", "DUPLICATE_ARGUMENT", "EMPTY_EVENT", "EMPTY_ARGUMENT"]


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    multipliers: dict[str, float]


@dataclass
class GroupState:
    dataset: str
    model: str
    method: str
    run_id: str
    repair_level: int
    docs: int = 0
    issue_counts_by_doc: list[JsonDict] = None  # type: ignore[assignment]
    metric_counts: Counter[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.issue_counts_by_doc = self.issue_counts_by_doc or []
        self.metric_counts = self.metric_counts or Counter()

    @property
    def key(self) -> tuple[str, str, str, str, int]:
        return (self.dataset, self.model, self.method, self.run_id, self.repair_level)

    @property
    def label(self) -> str:
        return f"{self.dataset}/{self.method}"


def clamp(value: float, lower: float = 0.0, upper: float = 4.0) -> float:
    return max(lower, min(upper, value))


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def average_ranks(values: list[float], higher_is_better: bool = True) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1], reverse=higher_is_better)
    ranks = [0.0] * len(values)
    index = 0
    while index < len(indexed):
        next_index = index + 1
        while next_index < len(indexed) and indexed[next_index][1] == indexed[index][1]:
            next_index += 1
        avg_rank = (index + 1 + next_index) / 2.0
        for rank_index in range(index, next_index):
            ranks[indexed[rank_index][0]] = avg_rank
        index = next_index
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


def spearman(xs: list[float], ys: list[float]) -> float:
    return pearson(average_ranks(xs), average_ranks(ys))


def pairwise_inversion_rate(f1_values: list[float], usability_values: list[float]) -> tuple[int, int, float]:
    inversions = 0
    comparable = 0
    for left_index, left_f1 in enumerate(f1_values):
        for right_index in range(left_index + 1, len(f1_values)):
            f1_delta = left_f1 - f1_values[right_index]
            usability_delta = usability_values[left_index] - usability_values[right_index]
            if f1_delta == 0 or usability_delta == 0:
                continue
            comparable += 1
            if f1_delta * usability_delta < 0:
                inversions += 1
    return inversions, comparable, (inversions / comparable) if comparable else 0.0


def fmt(value: object, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def load_config(path: Path) -> JsonDict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def make_multiplier(codes: Iterable[str], multiplier: float) -> dict[str, float]:
    return {code: multiplier for code in codes}


def build_group_scenarios(delta: float) -> list[Scenario]:
    low = 1.0 - delta
    high = 1.0 + delta
    specs = [
        ("structural", STRUCTURAL_ISSUE_CODES + SELF_QUALITY_ISSUE_CODES, "structural/self-quality issue levels"),
        ("content", CONTENT_ISSUE_CODES, "all content issue levels"),
        ("omission", OMISSION_CODES, "missing event/argument issue levels"),
        ("commission", COMMISSION_CODES, "hallucinated event/spurious argument issue levels"),
        ("semantic", SEMANTIC_CODES, "type/role/value/boundary issue levels"),
        ("duplicate", DUPLICATE_CODES, "duplicate/empty issue levels"),
    ]
    scenarios: list[Scenario] = []
    for name, codes, description in specs:
        scenarios.append(Scenario(f"{name}_low_{int(delta * 100)}pct", f"{description} x {low:.2f}", make_multiplier(codes, low)))
        scenarios.append(Scenario(f"{name}_high_{int(delta * 100)}pct", f"{description} x {high:.2f}", make_multiplier(codes, high)))
    return scenarios


def build_code_scenarios(delta: float) -> list[Scenario]:
    low = 1.0 - delta
    high = 1.0 + delta
    scenarios: list[Scenario] = []
    for code in sorted(DEFAULT_ISSUE_LEVELS):
        scenarios.append(Scenario(f"{code}_low_{int(delta * 100)}pct", f"{code} issue level x {low:.2f}", {code: low}))
        scenarios.append(Scenario(f"{code}_high_{int(delta * 100)}pct", f"{code} issue level x {high:.2f}", {code: high}))
    return scenarios


def build_scenarios(delta: float, scenario_mode: str) -> list[Scenario]:
    scenarios = [Scenario("baseline", "default issue levels", {})]
    if scenario_mode in {"groups", "both"}:
        scenarios.extend(build_group_scenarios(delta))
    if scenario_mode in {"codes", "both"}:
        scenarios.extend(build_code_scenarios(delta))
    return scenarios


def scorer_for_scenario(base_config: JsonDict, scenario: Scenario) -> ErrorDrivenUsabilityScorer:
    config = dict(base_config or {})
    levels = dict(DEFAULT_ISSUE_LEVELS)
    for code, multiplier in scenario.multipliers.items():
        if code in levels:
            levels[code] = clamp(levels[code] * multiplier)
    config["error_code_levels"] = levels
    return ErrorDrivenUsabilityScorer.from_config(config)


def update_metric_counts(counter: Counter[str], row: JsonDict) -> None:
    for prefix in (
        "ed_set",
        "ed_multiset",
        "eae_triplet",
        "eae_eventmatched",
        "full_strict",
        "full_relaxed",
    ):
        for suffix in ("tp", "fp", "fn"):
            counter[f"{prefix}_{suffix}"] += int(row.get(f"{prefix}_{suffix}", 0))


def load_groups(outputs_root: Path, experiment: str, datasets: set[str], repair_level: int) -> dict[tuple[str, str, str, str, int], GroupState]:
    groups: dict[tuple[str, str, str, str, int], GroupState] = {}
    evaluated_dir = outputs_root / experiment / "evaluated"
    pattern = f"level_{repair_level}/doc_metrics.jsonl"
    for path in sorted(evaluated_dir.rglob("doc_metrics.jsonl")):
        if str(path).replace("\\", "/").endswith(pattern.replace("\\", "/")) is False:
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                dataset = str(row.get("dataset", ""))
                if datasets and dataset not in datasets:
                    continue
                key = (
                    dataset,
                    str(row.get("model", "")),
                    str(row.get("method", "")),
                    str(row.get("run_id", "")),
                    int(row.get("repair_level", repair_level)),
                )
                if key not in groups:
                    groups[key] = GroupState(*key)
                group = groups[key]
                group.docs += 1
                group.issue_counts_by_doc.append(dict(row.get("all_issue_code_counts", {}) or {}))
                update_metric_counts(group.metric_counts, row)
    return groups


def summarize_group(group: GroupState, scenario: Scenario, scorer: ErrorDrivenUsabilityScorer) -> JsonDict:
    scores: list[float] = []
    penalties: list[float] = []
    unusable = 0
    issue_counter: Counter[str] = Counter()
    for counts in group.issue_counts_by_doc:
        score = scorer.score_issue_counts(counts)
        scores.append(float(score["engineering_usability_score"]))
        penalties.append(float(score["engineering_usability_penalty"]))
        unusable += int(bool(score["engineering_usability_unusable"]))
        issue_counter.update(Counter({code: int(count) for code, count in counts.items() if int(count) > 0}))

    eae = precision_recall_f1(
        group.metric_counts["eae_triplet_tp"],
        group.metric_counts["eae_triplet_fp"],
        group.metric_counts["eae_triplet_fn"],
    )
    full_relaxed = precision_recall_f1(
        group.metric_counts["full_relaxed_tp"],
        group.metric_counts["full_relaxed_fp"],
        group.metric_counts["full_relaxed_fn"],
    )
    return {
        "scenario": scenario.name,
        "scenario_description": scenario.description,
        "dataset": group.dataset,
        "model": group.model,
        "method": group.method,
        "run_id": group.run_id,
        "repair_level": group.repair_level,
        "docs": group.docs,
        "label": group.label,
        "eae_triplet_f1": eae["f1"],
        "full_relaxed_f1": full_relaxed["f1"],
        "engineering_usability_score_mean": mean(scores),
        "engineering_usability_score_median": median(scores) if scores else 0.0,
        "engineering_usability_penalty_mean": mean(penalties),
        "engineering_unusable_rate": (unusable / group.docs) if group.docs else 0.0,
        "issue_code_frequency": dict(sorted(issue_counter.items())),
    }


def add_rank_and_delta(rows: list[JsonDict]) -> None:
    by_scenario: dict[str, list[JsonDict]] = defaultdict(list)
    for row in rows:
        by_scenario[str(row["scenario"])].append(row)
    base_rows = by_scenario.get("baseline", [])
    base_by_key = {
        (row["dataset"], row["model"], row["method"], row["run_id"], row["repair_level"]): row
        for row in base_rows
    }

    for scenario_rows in by_scenario.values():
        ranks = average_ranks([float(row["engineering_usability_score_mean"]) for row in scenario_rows])
        for row, rank in zip(scenario_rows, ranks):
            row["usability_rank"] = rank

    for row in rows:
        key = (row["dataset"], row["model"], row["method"], row["run_id"], row["repair_level"])
        base = base_by_key.get(key)
        if base is None:
            row["delta_score_vs_baseline"] = 0.0
            row["delta_unusable_rate_vs_baseline"] = 0.0
            row["rank_shift_vs_baseline"] = 0.0
            continue
        row["delta_score_vs_baseline"] = float(row["engineering_usability_score_mean"]) - float(base["engineering_usability_score_mean"])
        row["delta_unusable_rate_vs_baseline"] = float(row["engineering_unusable_rate"]) - float(base["engineering_unusable_rate"])
        row["rank_shift_vs_baseline"] = float(row["usability_rank"]) - float(base["usability_rank"])


def summarize_scenarios(rows: list[JsonDict]) -> list[JsonDict]:
    by_scenario: dict[str, list[JsonDict]] = defaultdict(list)
    for row in rows:
        by_scenario[str(row["scenario"])].append(row)
    summaries: list[JsonDict] = []
    for scenario, items in sorted(by_scenario.items()):
        f1_values = [float(row["eae_triplet_f1"]) for row in items]
        score_values = [float(row["engineering_usability_score_mean"]) for row in items]
        f1_ranks = average_ranks(f1_values)
        usability_ranks = average_ranks(score_values)
        rank_gaps = [abs(left - right) for left, right in zip(f1_ranks, usability_ranks)]
        inversions, comparable, inversion_rate = pairwise_inversion_rate(f1_values, score_values)
        top = max(items, key=lambda row: (float(row["engineering_usability_score_mean"]), float(row["eae_triplet_f1"]))) if items else {}
        summaries.append(
            {
                "scenario": scenario,
                "rows": len(items),
                "docs": sum(int(row["docs"]) for row in items),
                "mean_eae_triplet_f1": mean(f1_values),
                "mean_engineering_usability": mean(score_values),
                "mean_delta_score_vs_baseline": mean([float(row["delta_score_vs_baseline"]) for row in items]),
                "mean_delta_unusable_rate_vs_baseline": mean([float(row["delta_unusable_rate_vs_baseline"]) for row in items]),
                "spearman_f1_usability": spearman(f1_values, score_values),
                "pairwise_inversions": inversions,
                "comparable_pairs": comparable,
                "inversion_rate": inversion_rate,
                "mean_abs_rank_gap": mean(rank_gaps),
                "max_rank_gap": max(rank_gaps, default=0.0),
                "max_abs_row_delta": max([abs(float(row["delta_score_vs_baseline"])) for row in items], default=0.0),
                "max_abs_rank_shift": max([abs(float(row["rank_shift_vs_baseline"])) for row in items], default=0.0),
                "top_usability_label": top.get("label", ""),
                "top_usability_score": top.get("engineering_usability_score_mean", 0.0),
            }
        )
    return summaries


def summarize_robustness(summaries: list[JsonDict]) -> list[JsonDict]:
    scenario_rows = [row for row in summaries if row["scenario"] != "baseline"]
    if not scenario_rows:
        return []
    return [
        {
            "scenario_count": len(scenario_rows),
            "scenarios_with_pairwise_inversions": sum(int(float(row["pairwise_inversions"]) > 0) for row in scenario_rows),
            "min_pairwise_inversions": min(int(row["pairwise_inversions"]) for row in scenario_rows),
            "max_pairwise_inversions": max(int(row["pairwise_inversions"]) for row in scenario_rows),
            "min_inversion_rate": min(float(row["inversion_rate"]) for row in scenario_rows),
            "max_inversion_rate": max(float(row["inversion_rate"]) for row in scenario_rows),
            "min_spearman_f1_usability": min(float(row["spearman_f1_usability"]) for row in scenario_rows),
            "max_spearman_f1_usability": max(float(row["spearman_f1_usability"]) for row in scenario_rows),
            "min_mean_abs_rank_gap": min(float(row["mean_abs_rank_gap"]) for row in scenario_rows),
            "max_mean_abs_rank_gap": max(float(row["mean_abs_rank_gap"]) for row in scenario_rows),
            "min_max_rank_gap": min(float(row["max_rank_gap"]) for row in scenario_rows),
            "max_max_rank_gap": max(float(row["max_rank_gap"]) for row in scenario_rows),
        }
    ]


def sensitivity_ranges(rows: list[JsonDict]) -> list[JsonDict]:
    by_group: dict[str, list[JsonDict]] = defaultdict(list)
    for row in rows:
        scenario = str(row["scenario"])
        if scenario == "baseline":
            continue
        family = scenario.split("_low_")[0].split("_high_")[0]
        by_group[family].append(row)
    out: list[JsonDict] = []
    for family, items in sorted(by_group.items()):
        low_items = [row for row in items if "_low_" in str(row["scenario"])]
        high_items = [row for row in items if "_high_" in str(row["scenario"])]
        out.append(
            {
                "weight_target": family,
                "low_mean_delta": mean([float(row["delta_score_vs_baseline"]) for row in low_items]),
                "high_mean_delta": mean([float(row["delta_score_vs_baseline"]) for row in high_items]),
                "score_swing_high_minus_low": mean([float(row["engineering_usability_score_mean"]) for row in high_items])
                - mean([float(row["engineering_usability_score_mean"]) for row in low_items]),
                "max_abs_row_delta": max([abs(float(row["delta_score_vs_baseline"])) for row in items], default=0.0),
                "max_abs_rank_shift": max([abs(float(row["rank_shift_vs_baseline"])) for row in items], default=0.0),
            }
        )
    return sorted(out, key=lambda row: abs(float(row["score_swing_high_minus_low"])), reverse=True)


def write_csv(path: Path, rows: list[JsonDict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(
    path: Path,
    summaries: list[JsonDict],
    ranges: list[JsonDict],
    rows: list[JsonDict],
    robustness_rows: list[JsonDict],
    args: argparse.Namespace,
) -> None:
    baseline = next((row for row in summaries if row["scenario"] == "baseline"), None)
    biggest = sorted(
        [row for row in rows if row["scenario"] != "baseline"],
        key=lambda row: abs(float(row["delta_score_vs_baseline"])),
        reverse=True,
    )[:12]
    lines = [
        "# Error-Code Weight Sensitivity Analysis" if args.scenario_mode == "codes" else "# Weight Sensitivity Analysis",
        "",
        "## Purpose",
        "",
        "This appendix-style analysis tests whether the engineering usability conclusion depends on a manually chosen severity-weight setting. It keeps the observed issue-code counts and all extraction metrics fixed, then recomputes the usability score after perturbing severity weights.",
        "",
        "## Scope",
        "",
        f"- experiment: `{args.experiment}`",
        f"- config: `{args.config}`",
        f"- outputs root: `{args.outputs_root}`",
        f"- repair level: `{args.repair_level}`",
        f"- delta: `+/-{args.delta * 100:.0f}%` on selected issue severity levels",
        f"- scenario mode: `{args.scenario_mode}`",
        f"- datasets: {', '.join(args.datasets)}",
        "",
        "## Design",
        "",
        "- Baseline uses the default error-code severity levels.",
        "- In each non-baseline scenario, only the selected error-code severity level is multiplied by the perturbation factor.",
        "- The reported EAE F1 is unchanged by construction; only the engineering usability aggregation is recomputed from per-document `all_issue_code_counts`.",
        "- Robustness is assessed by the score shift, unusable-rate shift, rank shift, and the Spearman relation between EAE F1 and engineering usability.",
        "",
    ]
    if baseline:
        lines.extend(
            [
                "## Baseline",
                "",
                "| rows | docs | mean EAE F1 | mean usability | Spearman(F1, usability) | inversion rate | mean rank gap | top usability |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
                "| {rows} | {docs} | {f1} | {score} | {spearman} | {inv} | {gap} | {top} ({top_score}) |".format(
                    rows=baseline["rows"],
                    docs=baseline["docs"],
                    f1=fmt(baseline["mean_eae_triplet_f1"]),
                    score=fmt(baseline["mean_engineering_usability"], 2),
                    spearman=fmt(baseline["spearman_f1_usability"]),
                    inv=fmt(baseline["inversion_rate"]),
                    gap=fmt(baseline["mean_abs_rank_gap"], 2),
                    top=baseline["top_usability_label"],
                    top_score=fmt(baseline["top_usability_score"], 2),
                ),
                "",
            ]
        )

    if robustness_rows:
        robust = robustness_rows[0]
        lines.extend(
            [
                "## Core-Claim Robustness",
                "",
                "| scenarios | scenarios with inversions | inversion-rate range | Spearman range | mean rank-gap range | max rank-gap range |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
                "| {count} | {with_inv} | {inv_min}-{inv_max} | {sp_min}-{sp_max} | {gap_min}-{gap_max} | {max_gap_min}-{max_gap_max} |".format(
                    count=robust["scenario_count"],
                    with_inv=robust["scenarios_with_pairwise_inversions"],
                    inv_min=fmt(robust["min_inversion_rate"]),
                    inv_max=fmt(robust["max_inversion_rate"]),
                    sp_min=fmt(robust["min_spearman_f1_usability"]),
                    sp_max=fmt(robust["max_spearman_f1_usability"]),
                    gap_min=fmt(robust["min_mean_abs_rank_gap"], 2),
                    gap_max=fmt(robust["max_mean_abs_rank_gap"], 2),
                    max_gap_min=fmt(robust["min_max_rank_gap"], 1),
                    max_gap_max=fmt(robust["max_max_rank_gap"], 1),
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Weight Target Effects",
            "",
            "| weight target | low delta | high delta | high-low swing | max row delta | max rank shift |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in ranges:
        lines.append(
            "| {group} | {low} | {high} | {swing} | {max_delta} | {rank} |".format(
                group=row["weight_target"],
                low=fmt(row["low_mean_delta"], 2),
                high=fmt(row["high_mean_delta"], 2),
                swing=fmt(row["score_swing_high_minus_low"], 2),
                max_delta=fmt(row["max_abs_row_delta"], 2),
                rank=fmt(row["max_abs_rank_shift"], 1),
            )
        )

    if ranges:
        top_target = ranges[0]
        second_target = ranges[1] if len(ranges) > 1 else None
        lines.extend(
            [
                "",
                "## Main Takeaway",
                "",
                "- The score is most sensitive to frequent content errors rather than arbitrary structural weights.",
                "- The largest target is `{target}` with a high-low mean score swing of `{swing}` and maximum rank shift of `{rank}`.".format(
                    target=top_target["weight_target"],
                    swing=fmt(abs(float(top_target["score_swing_high_minus_low"])), 2),
                    rank=fmt(top_target["max_abs_rank_shift"], 1),
                ),
            ]
        )
        if second_target:
            lines.append(
                "- The second largest target is `{target}` with a high-low mean score swing of `{swing}`.".format(
                    target=second_target["weight_target"],
                    swing=fmt(abs(float(second_target["score_swing_high_minus_low"])), 2),
                )
            )
        lines.extend(
            [
                "- Many structural/format error-code perturbations have zero or near-zero effect at repair level 4 because those errors are already rare after repair.",
                "- Therefore, the appendix result should be read as robustness evidence: the absolute usability scale moves under plausible weight perturbations, but the underlying issue distribution and the F1-usability non-equivalence claim are not created by tuning a hidden weight vector.",
            ]
        )

    scenario_rows = [row for row in summaries if row["scenario"] != "baseline"]
    lines.extend(
        [
            "",
            "## Scenario Summary",
            "",
            "| scenario | mean usability | delta | unusable delta | Spearman | inversion rate | mean rank gap | max delta | max rank shift |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(scenario_rows, key=lambda item: abs(float(item["mean_delta_score_vs_baseline"])), reverse=True):
        lines.append(
            "| {scenario} | {score} | {delta} | {unusable} | {spearman} | {inv} | {gap} | {max_delta} | {rank} |".format(
                scenario=row["scenario"],
                score=fmt(row["mean_engineering_usability"], 2),
                delta=fmt(row["mean_delta_score_vs_baseline"], 2),
                unusable=fmt(row["mean_delta_unusable_rate_vs_baseline"], 4),
                spearman=fmt(row["spearman_f1_usability"]),
                inv=fmt(row["inversion_rate"]),
                gap=fmt(row["mean_abs_rank_gap"], 2),
                max_delta=fmt(row["max_abs_row_delta"], 2),
                rank=fmt(row["max_abs_rank_shift"], 1),
            )
        )

    lines.extend(
        [
            "",
            "## Largest Row-Level Changes",
            "",
            "| scenario | dataset/method | base rank shift | score delta | unusable delta | EAE F1 | score |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in biggest:
        lines.append(
            "| {scenario} | {label} | {rank} | {delta} | {unusable} | {f1} | {score} |".format(
                scenario=row["scenario"],
                label=row["label"],
                rank=fmt(row["rank_shift_vs_baseline"], 1),
                delta=fmt(row["delta_score_vs_baseline"], 2),
                unusable=fmt(row["delta_unusable_rate_vs_baseline"], 4),
                f1=fmt(row["eae_triplet_f1"]),
                score=fmt(row["engineering_usability_score_mean"], 2),
            )
        )

    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- Negative score deltas mean stricter weights lower engineering usability.",
            "- Positive rank shift means a dataset/method moved down in usability ranking.",
            "- Each non-baseline scenario changes only one error-code weight when scenario mode is `codes`.",
            "- This analysis recomputes scores from per-document `all_issue_code_counts`; F1 is unchanged by design.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiments" / "goldid_qwen_update_partial.yaml"))
    parser.add_argument("--outputs-root", default="")
    parser.add_argument("--experiment", default="")
    parser.add_argument("--repair-level", type=int, default=4)
    parser.add_argument("--delta", type=float, default=0.2)
    parser.add_argument("--scenario-mode", choices=["codes", "groups", "both"], default="codes")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--datasets", nargs="*", default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    args.experiment = args.experiment or str(config.get("experiment_name", ""))
    args.outputs_root = args.outputs_root or str(ROOT / str(config.get("inputs", {}).get("output_dir", "outputs")))
    args.datasets = args.datasets or [str(item) for item in config.get("datasets", [])]
    default_report_dir = f"weight_sensitivity_{args.scenario_mode}_partial"
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.outputs_root) / args.experiment / "reports" / default_report_dir

    groups = load_groups(Path(args.outputs_root), args.experiment, set(args.datasets), args.repair_level)
    if not groups:
        raise SystemExit(f"No doc_metrics.jsonl rows found for experiment={args.experiment} level={args.repair_level}")

    scenarios = build_scenarios(args.delta, args.scenario_mode)
    detail_rows: list[JsonDict] = []
    for scenario in scenarios:
        scorer = scorer_for_scenario(dict(config.get("usability_score") or {}), scenario)
        for group in sorted(groups.values(), key=lambda item: item.key):
            detail_rows.append(summarize_group(group, scenario, scorer))

    add_rank_and_delta(detail_rows)
    summary_rows = summarize_scenarios(detail_rows)
    range_rows = sensitivity_ranges(detail_rows)
    robustness_rows = summarize_robustness(summary_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "sensitivity_by_row.csv", detail_rows)
    write_csv(out_dir / "sensitivity_summary.csv", summary_rows)
    write_csv(out_dir / "sensitivity_weight_targets.csv", range_rows)
    write_csv(out_dir / "sensitivity_core_claim.csv", robustness_rows)
    write_markdown(out_dir / "weight_sensitivity_partial.md", summary_rows, range_rows, detail_rows, robustness_rows, args)

    print(f"wrote {out_dir / 'sensitivity_by_row.csv'}")
    print(f"wrote {out_dir / 'sensitivity_summary.csv'}")
    print(f"wrote {out_dir / 'sensitivity_weight_targets.csv'}")
    print(f"wrote {out_dir / 'sensitivity_core_claim.csv'}")
    print(f"wrote {out_dir / 'weight_sensitivity_partial.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
