#!/usr/bin/env python3
"""Build a comparison report and SVG figures for evaluation experiments."""

from __future__ import annotations

import csv
import html
import itertools
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
FIG_DIR = OUTPUTS / "figures"
REPORT = OUTPUTS / "eval_method_comparison_report.md"

CONDITION_SPECS = [
    ("eval_e1_0shot_fewshot", None),
    ("eval_e2_schema_e", "E2_schema_e"),
    ("eval_e3_code4struct", "E3_code4struct"),
    ("eval_e4_randomshot", "E4_randomshot"),
]

CONDITION_LABELS = {
    "E1_few_shot": "E1 few-shot",
    "E1_zero_shot": "E1 zero-shot",
    "E2_schema_e": "E2 schema-e",
    "E3_code4struct": "E3 code4struct",
    "E4_randomshot": "E4 random-shot",
}

CONDITION_COLORS = {
    "E1_few_shot": "#3b82f6",
    "E1_zero_shot": "#64748b",
    "E2_schema_e": "#14b8a6",
    "E3_code4struct": "#f59e0b",
    "E4_randomshot": "#ef4444",
}

EXPERIMENT_LABELS = {
    "eval_e1_0shot_fewshot": "E1 zero/few-shot",
    "eval_e2_schema_e": "E2 schema-e",
    "eval_e3_code4struct": "E3 code4struct",
    "eval_e4_randomshot": "E4 random-shot",
}

BG = "#ffffff"
TEXT = "#111827"
MUTED = "#64748b"
GRID = "#e5e7eb"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def rank(values: list[float], reverse: bool = True) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1], reverse=reverse)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    rx = rank(xs)
    ry = rank(ys)
    mx = mean(rx)
    my = mean(ry)
    cov = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    vx = sum((x - mx) ** 2 for x in rx)
    vy = sum((y - my) ** 2 for y in ry)
    if vx == 0 or vy == 0:
        return float("nan")
    return cov / math.sqrt(vx * vy)


def load_condition_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for exp, condition_override in CONDITION_SPECS:
        path = OUTPUTS / exp / "reports" / "main_results.csv"
        with path.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if int(float(row["repair_level"])) != 4:
                    continue
                docs = int(float(row["docs"]))
                if docs <= 0:
                    continue
                condition = condition_override or row["method"]
                rows.append(
                    {
                        "experiment": exp,
                        "condition": condition,
                        "dataset": row["dataset"],
                        "f1": float(row["eae_triplet_f1"]),
                        "usability": float(row["engineering_usability_score_mean"]),
                        "unusable": float(row["engineering_unusable_rate"]),
                        "docs": docs,
                    }
                )
    return rows


def load_experiment_rows() -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = {}
    for exp, _ in CONDITION_SPECS:
        rows: list[dict[str, object]] = []
        path = OUTPUTS / exp / "reports" / "main_results.csv"
        with path.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if int(float(row["repair_level"])) != 4:
                    continue
                docs = int(float(row["docs"]))
                if docs <= 0:
                    continue
                rows.append(
                    {
                        "dataset": row["dataset"],
                        "method": row["method"],
                        "f1": float(row["eae_triplet_f1"]),
                        "usability": float(row["engineering_usability_score_mean"]),
                        "unusable": float(row["engineering_unusable_rate"]),
                        "docs": docs,
                    }
                )
        result[exp] = rows
    return result


def aggregate_by_condition(rows: list[dict[str, object]], datasets: set[str] | None = None) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if datasets is not None and row["dataset"] not in datasets:
            continue
        grouped[str(row["condition"])].append(row)
    out = []
    for condition, items in grouped.items():
        out.append(
            {
                "condition": condition,
                "label": CONDITION_LABELS.get(condition, condition),
                "n": len(items),
                "f1": mean(float(item["f1"]) for item in items),
                "usability": mean(float(item["usability"]) for item in items),
                "unusable": mean(float(item["unusable"]) for item in items),
            }
        )
    return sorted(out, key=lambda item: float(item["f1"]), reverse=True)


def pairwise_inversions(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    by_dataset: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for row in rows:
        by_dataset[str(row["dataset"])][str(row["condition"])] = row
    conditions = sorted({str(row["condition"]) for row in rows})
    out = []
    for left, right in itertools.combinations(conditions, 2):
        compared = 0
        inversions = 0
        examples = []
        for dataset, values in by_dataset.items():
            if left not in values or right not in values:
                continue
            compared += 1
            lrow = values[left]
            rrow = values[right]
            f1_delta = float(lrow["f1"]) - float(rrow["f1"])
            usability_delta = float(lrow["usability"]) - float(rrow["usability"])
            if f1_delta * usability_delta < 0:
                inversions += 1
                high = lrow if float(lrow["f1"]) > float(rrow["f1"]) else rrow
                low = rrow if high is lrow else lrow
                examples.append(
                    {
                        "dataset": dataset,
                        "high_condition": high["condition"],
                        "high_f1": float(high["f1"]),
                        "high_usability": float(high["usability"]),
                        "low_condition": low["condition"],
                        "low_f1": float(low["f1"]),
                        "low_usability": float(low["usability"]),
                    }
                )
        out.append(
            {
                "left": left,
                "right": right,
                "compared": compared,
                "inversions": inversions,
                "rate": inversions / compared if compared else 0.0,
                "examples": examples,
            }
        )
    return sorted(out, key=lambda item: (-float(item["rate"]), str(item["left"]), str(item["right"])))


def aggregate_inversions(agg: list[dict[str, object]]) -> list[tuple[dict[str, object], dict[str, object]]]:
    inversions = []
    for left, right in itertools.combinations(agg, 2):
        if (float(left["f1"]) - float(right["f1"])) * (
            float(left["usability"]) - float(right["usability"])
        ) < 0:
            high = left if float(left["f1"]) > float(right["f1"]) else right
            low = right if high is left else left
            inversions.append((high, low))
    return inversions


def experiment_summary(experiment_rows: dict[str, list[dict[str, object]]]) -> list[dict[str, object]]:
    out = []
    for exp, rows in experiment_rows.items():
        inv = 0
        total = 0
        for left, right in itertools.combinations(rows, 2):
            total += 1
            if (float(left["f1"]) - float(right["f1"])) * (
                float(left["usability"]) - float(right["usability"])
            ) < 0:
                inv += 1
        f1s = [float(row["f1"]) for row in rows]
        usability = [float(row["usability"]) for row in rows]
        out.append(
            {
                "experiment": exp,
                "label": EXPERIMENT_LABELS.get(exp, exp),
                "n": len(rows),
                "f1": mean(f1s),
                "usability": mean(usability),
                "unusable": mean(float(row["unusable"]) for row in rows),
                "spearman": spearman(f1s, usability),
                "inversions": inv,
                "pairs": total,
                "inversion_rate": inv / total if total else 0.0,
            }
        )
    return out


def svg_header(width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="{BG}"/>',
        "<style>",
        "text{font-family:Inter,Segoe UI,Arial,sans-serif;fill:#111827}",
        ".title{font-size:20px;font-weight:700}",
        ".subtitle{font-size:12px;fill:#64748b}",
        ".axis{font-size:11px;fill:#64748b}",
        ".label{font-size:12px}",
        ".small{font-size:10px;fill:#64748b}",
        "</style>",
    ]


def write_svg(path: Path, parts: list[str]) -> None:
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def text(x: float, y: float, value: object, cls: str = "", anchor: str = "start") -> str:
    cls_attr = f' class="{cls}"' if cls else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{cls_attr}>{esc(value)}</text>'


def draw_grouped_metric_bars(path: Path, rows: list[dict[str, object]], title: str, subtitle: str) -> None:
    width, height = 980, 500
    margin_left, margin_right = 92, 42
    top, bottom = 72, 94
    panel_gap = 76
    panel_width = (width - margin_left - margin_right - panel_gap) / 2
    panel_height = height - top - bottom
    max_f1 = max(0.32, max(float(row["f1"]) for row in rows) * 1.14)
    max_u = max(40, max(float(row["usability"]) for row in rows) * 1.16)
    parts = svg_header(width, height)
    parts.append(text(28, 34, title, "title"))
    parts.append(text(28, 54, subtitle, "subtitle"))

    def panel(x0: float, title_text: str, metric: str, ymax: float, value_fmt: str) -> None:
        y0 = top
        for frac in [0, 0.25, 0.5, 0.75, 1]:
            y = y0 + panel_height * (1 - frac)
            parts.append(f'<line x1="{x0}" x2="{x0 + panel_width}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
            parts.append(text(x0 - 8, y + 4, f"{ymax * frac:.2f}" if ymax <= 1 else f"{ymax * frac:.0f}", "axis", "end"))
        parts.append(f'<line x1="{x0}" x2="{x0 + panel_width}" y1="{y0 + panel_height:.1f}" y2="{y0 + panel_height:.1f}" stroke="#94a3b8"/>')
        parts.append(text(x0, y0 - 16, title_text, "label"))
        slot = panel_width / len(rows)
        bar_width = min(58, slot * 0.56)
        for idx, row in enumerate(rows):
            value = float(row[metric])
            h = panel_height * value / ymax
            x = x0 + idx * slot + (slot - bar_width) / 2
            y = y0 + panel_height - h
            color = CONDITION_COLORS.get(str(row["condition"]), "#64748b")
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{h:.1f}" rx="3" fill="{color}"/>')
            parts.append(text(x + bar_width / 2, y - 7, value_fmt.format(value), "small", "middle"))
            label = str(row["label"])
            parts.append(
                f'<text x="{x + bar_width / 2:.1f}" y="{y0 + panel_height + 20:.1f}" '
                'text-anchor="end" class="axis" transform="rotate(-34 '
                f'{x + bar_width / 2:.1f} {y0 + panel_height + 20:.1f})">{esc(label)}</text>'
            )

    panel(margin_left, "EAE triplet F1", "f1", max_f1, "{:.3f}")
    panel(margin_left + panel_width + panel_gap, "工程可用性分", "usability", max_u, "{:.1f}")
    parts.append("</svg>")
    write_svg(path, parts)


def draw_scatter(path: Path, rows: list[dict[str, object]], title: str, subtitle: str) -> None:
    width, height = 980, 620
    x0, y0 = 86, 82
    plot_w, plot_h = 700, 438
    legend_x = 820
    f1_max = max(float(row["f1"]) for row in rows) * 1.1
    u_max = max(float(row["usability"]) for row in rows) * 1.1
    f1_max = max(f1_max, 0.55)
    u_max = max(u_max, 70)
    parts = svg_header(width, height)
    parts.append(text(28, 34, title, "title"))
    parts.append(text(28, 54, subtitle, "subtitle"))
    for frac in [0, 0.25, 0.5, 0.75, 1]:
        x = x0 + plot_w * frac
        y = y0 + plot_h * (1 - frac)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0}" y2="{y0 + plot_h}" stroke="{GRID}"/>')
        parts.append(f'<line x1="{x0}" x2="{x0 + plot_w}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
        parts.append(text(x, y0 + plot_h + 22, f"{f1_max * frac:.2f}", "axis", "middle"))
        parts.append(text(x0 - 10, y + 4, f"{u_max * frac:.0f}", "axis", "end"))
    parts.append(f'<rect x="{x0}" y="{y0}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#94a3b8"/>')
    parts.append(text(x0 + plot_w / 2, y0 + plot_h + 54, "EAE triplet F1", "axis", "middle"))
    parts.append(f'<text x="22" y="{y0 + plot_h / 2:.1f}" class="axis" transform="rotate(-90 22 {y0 + plot_h / 2:.1f})" text-anchor="middle">工程可用性分</text>')

    for row in rows:
        x = x0 + plot_w * float(row["f1"]) / f1_max
        y = y0 + plot_h * (1 - float(row["usability"]) / u_max)
        color = CONDITION_COLORS.get(str(row["condition"]), "#64748b")
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.8" fill="{color}" fill-opacity="0.78" stroke="#ffffff" stroke-width="1.4">')
        parts.append(
            f'<title>{esc(CONDITION_LABELS.get(str(row["condition"]), row["condition"]))} / '
            f'{esc(row["dataset"])}: F1={float(row["f1"]):.4f}, usability={float(row["usability"]):.2f}</title>'
        )
        parts.append("</circle>")
    parts.append(text(legend_x, y0, "方法条件", "label"))
    for idx, condition in enumerate(CONDITION_LABELS):
        y = y0 + 28 + idx * 28
        color = CONDITION_COLORS.get(condition, "#64748b")
        parts.append(f'<circle cx="{legend_x + 8}" cy="{y - 4}" r="6" fill="{color}"/>')
        parts.append(text(legend_x + 24, y, CONDITION_LABELS[condition], "axis"))
    parts.append(text(legend_x, y0 + 204, "每个点是一个", "small"))
    parts.append(text(legend_x, y0 + 220, "数据集-方法结果", "small"))
    parts.append("</svg>")
    write_svg(path, parts)


def draw_heatmap(path: Path, rates: list[dict[str, object]], title: str, subtitle: str) -> None:
    conditions = list(CONDITION_LABELS)
    rate_by_pair = {}
    count_by_pair = {}
    for item in rates:
        a, b = str(item["left"]), str(item["right"])
        rate_by_pair[(a, b)] = float(item["rate"])
        rate_by_pair[(b, a)] = float(item["rate"])
        count_by_pair[(a, b)] = f'{item["inversions"]}/{item["compared"]}'
        count_by_pair[(b, a)] = f'{item["inversions"]}/{item["compared"]}'

    width, height = 920, 620
    left, top = 210, 94
    cell = 84
    parts = svg_header(width, height)
    parts.append(text(28, 34, title, "title"))
    parts.append(text(28, 54, subtitle, "subtitle"))
    for idx, condition in enumerate(conditions):
        label = CONDITION_LABELS[condition]
        x = left + idx * cell + cell / 2
        y = top - 12
        parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="start" class="axis" '
            f'transform="rotate(-36 {x:.1f} {y:.1f})">{esc(label)}</text>'
        )
        parts.append(text(left - 14, top + idx * cell + cell / 2 + 4, label, "axis", "end"))
    for r_idx, row_cond in enumerate(conditions):
        for c_idx, col_cond in enumerate(conditions):
            x = left + c_idx * cell
            y = top + r_idx * cell
            if row_cond == col_cond:
                fill = "#f8fafc"
                label = "-"
                sub = ""
            else:
                value = rate_by_pair.get((row_cond, col_cond), 0.0)
                red = int(248 - 65 * value)
                green = int(250 - 168 * value)
                blue = int(252 - 194 * value)
                fill = f"rgb({red},{green},{blue})"
                label = f"{value:.0%}"
                sub = count_by_pair.get((row_cond, col_cond), "")
            parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="#ffffff" stroke-width="2"/>')
            parts.append(text(x + cell / 2, y + cell / 2 - 2, label, "label", "middle"))
            if sub:
                parts.append(text(x + cell / 2, y + cell / 2 + 17, sub, "small", "middle"))
    parts.append(text(left, top + cell * len(conditions) + 36, "数字为逐数据集方法对反转率；括号内为反转数/可比数据集数。", "subtitle"))
    parts.append("</svg>")
    write_svg(path, parts)


def draw_experiment_bubbles(path: Path, rows: list[dict[str, object]]) -> None:
    width, height = 920, 560
    x0, y0 = 92, 82
    plot_w, plot_h = 650, 360
    f1_max = max(float(row["f1"]) for row in rows) * 1.15
    u_max = max(float(row["usability"]) for row in rows) * 1.2
    f1_max = max(f1_max, 0.32)
    u_max = max(u_max, 45)
    parts = svg_header(width, height)
    parts.append(text(28, 34, "实验级 F1-工程可用性关系", "title"))
    parts.append(text(28, 54, "每个点是一个实验；圆越大，实验内数据集-方法反转率越高。", "subtitle"))
    for frac in [0, 0.25, 0.5, 0.75, 1]:
        x = x0 + plot_w * frac
        y = y0 + plot_h * (1 - frac)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0}" y2="{y0 + plot_h}" stroke="{GRID}"/>')
        parts.append(f'<line x1="{x0}" x2="{x0 + plot_w}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
        parts.append(text(x, y0 + plot_h + 22, f"{f1_max * frac:.2f}", "axis", "middle"))
        parts.append(text(x0 - 10, y + 4, f"{u_max * frac:.0f}", "axis", "end"))
    parts.append(f'<rect x="{x0}" y="{y0}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#94a3b8"/>')
    parts.append(text(x0 + plot_w / 2, y0 + plot_h + 54, "平均 EAE triplet F1", "axis", "middle"))
    parts.append(f'<text x="24" y="{y0 + plot_h / 2:.1f}" class="axis" transform="rotate(-90 24 {y0 + plot_h / 2:.1f})" text-anchor="middle">平均工程可用性分</text>')

    colors = ["#2563eb", "#059669", "#d97706", "#dc2626"]
    for idx, row in enumerate(rows):
        x = x0 + plot_w * float(row["f1"]) / f1_max
        y = y0 + plot_h * (1 - float(row["usability"]) / u_max)
        radius = 10 + 28 * float(row["inversion_rate"])
        color = colors[idx % len(colors)]
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{color}" fill-opacity="0.22" stroke="{color}" stroke-width="2"/>')
        parts.append(text(x + radius + 6, y + 4, row["label"], "axis"))
    parts.append(text(772, y0, "反转率", "label"))
    for idx, value in enumerate([0.18, 0.31, 0.46]):
        y = y0 + 34 + idx * 48
        radius = 10 + 28 * value
        parts.append(f'<circle cx="792" cy="{y}" r="{radius:.1f}" fill="#94a3b8" fill-opacity="0.2" stroke="#64748b"/>')
        parts.append(text(828, y + 4, f"{value:.0%}", "axis"))
    parts.append("</svg>")
    write_svg(path, parts)


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def build_report() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_condition_rows()
    experiment_rows = load_experiment_rows()
    overall = aggregate_by_condition(rows)
    datasets_by_condition = defaultdict(set)
    for row in rows:
        datasets_by_condition[str(row["condition"])].add(str(row["dataset"]))
    common_datasets = set.intersection(*datasets_by_condition.values())
    common = aggregate_by_condition(rows, common_datasets)
    pairwise = pairwise_inversions(rows)
    exp_summary = experiment_summary(experiment_rows)

    draw_grouped_metric_bars(
        FIG_DIR / "method_overall.svg",
        overall,
        "方法条件总体均值对比",
        "按所有可用数据集统计；E3 只有 8 个数据集，其余条件为 10 个。",
    )
    draw_grouped_metric_bars(
        FIG_DIR / "method_common.svg",
        common,
        "共同数据集上的方法均值对比",
        "仅使用五个方法条件共同覆盖的 8 个数据集，避免数据集覆盖差异影响。",
    )
    draw_scatter(
        FIG_DIR / "method_dataset_scatter.svg",
        rows,
        "数据集-方法粒度散点图",
        "横轴为 EAE triplet F1，纵轴为工程可用性分；同一方向不总是一致。",
    )
    draw_heatmap(
        FIG_DIR / "method_inversion_heatmap.svg",
        pairwise,
        "方法对逐数据集反转热力图",
        "当一个方法 F1 更高但工程可用性更低时，记为一次反转。",
    )
    draw_experiment_bubbles(FIG_DIR / "experiment_relation.svg", exp_summary)

    agg_inv = aggregate_inversions(overall)
    common_inv = aggregate_inversions(common)

    overall_rows = [
        [
            item["label"],
            item["n"],
            f'{float(item["f1"]):.4f}',
            f'{float(item["usability"]):.2f}',
            f'{float(item["unusable"]):.3f}',
        ]
        for item in overall
    ]
    common_rows = [
        [
            item["label"],
            item["n"],
            f'{float(item["f1"]):.4f}',
            f'{float(item["usability"]):.2f}',
            f'{float(item["unusable"]):.3f}',
        ]
        for item in common
    ]
    exp_rows = [
        [
            item["label"],
            item["n"],
            f'{float(item["f1"]):.4f}',
            f'{float(item["usability"]):.2f}',
            f'{float(item["spearman"]):.3f}',
            f'{item["inversions"]}/{item["pairs"]}',
            f'{float(item["inversion_rate"]):.1%}',
        ]
        for item in exp_summary
    ]
    pair_rows = [
        [
            CONDITION_LABELS[item["left"]],
            CONDITION_LABELS[item["right"]],
            f'{item["inversions"]}/{item["compared"]}',
            f'{float(item["rate"]):.1%}',
        ]
        for item in pairwise
    ]

    lines = [
        "# 实验方法对比总结",
        "",
        "## 结论",
        "",
        "1. 从实验级和方法级结果看，EAE triplet F1 与工程可用性正相关但不能互相替代。",
        "2. `E3 code4struct` 是最典型的反转来源：它的平均 F1 最低，但平均工程可用性最高，说明结构化约束提升了工程可处理性，同时牺牲了抽取覆盖或匹配质量。",
        "3. `E4 random-shot` 与 `E1 few-shot` 的总体 F1 接近，`E4 random-shot` 的工程可用性略高；在共同 8 个数据集上二者也出现聚合反转。",
        "4. `E1 few-shot` 相比 `E1 zero-shot` 总体更好，但逐数据集仍有反转，说明提示增强并不稳定地同步提升两个指标。",
        "",
        "## 方法总体对比",
        "",
        "![方法条件总体均值对比](figures/method_overall.svg)",
        "",
        md_table(["方法条件", "数据集数", "平均 F1", "平均工程可用性", "平均不可用率"], overall_rows),
        "",
        f"总体方法聚合反转为 `{len(agg_inv)}/10`。具体反转均由 `E3 code4struct` 触发：其他方法 F1 更高，但工程可用性低于 `E3 code4struct`。",
        "",
        "## 共同数据集对比",
        "",
        "![共同数据集上的方法均值对比](figures/method_common.svg)",
        "",
        f"共同数据集为：{', '.join(sorted(common_datasets))}。",
        "",
        md_table(["方法条件", "共同数据集数", "平均 F1", "平均工程可用性", "平均不可用率"], common_rows),
        "",
        f"共同数据集上的聚合反转为 `{len(common_inv)}/10`，比全量口径更多，说明覆盖数据集差异不是反转结论的主要原因。",
        "",
        "## 数据集-方法散点",
        "",
        "![数据集-方法粒度散点图](figures/method_dataset_scatter.svg)",
        "",
        "散点图显示，很多点并不沿着一条单调趋势分布。高 F1 方法在 CASIE_p、RAMS_1.0c、data-speed++、en_fin 等数据集上会出现工程可用性落后的情况。",
        "",
        "## 方法对反转",
        "",
        "![方法对逐数据集反转热力图](figures/method_inversion_heatmap.svg)",
        "",
        md_table(["方法 A", "方法 B", "反转数/可比数", "反转率"], pair_rows),
        "",
        "反转率最高的几组都涉及 `E3 code4struct`：它几乎在所有共同数据集上都表现为 F1 更低但工程可用性更高。",
        "",
        "## 实验级关系",
        "",
        "![实验级 F1-工程可用性关系](figures/experiment_relation.svg)",
        "",
        md_table(["实验", "行数", "平均 F1", "平均工程可用性", "Spearman", "反转数/总对数", "反转率"], exp_rows),
        "",
        "实验级看，`E4 random-shot` 的 F1-工程可用性排序一致性最强，`E3 code4struct` 的排序关系最弱。整体仍支持之前结论：F1 是抽取质量指标，工程可用性衡量输出是否能被系统稳定消费，两者相关但不是同一个目标。",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build_report()
