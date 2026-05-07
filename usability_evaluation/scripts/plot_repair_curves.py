from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean


@dataclass
class Row:
    dataset: str
    repair_level: int
    eae_triplet_f1: float
    full_relaxed_f1: float
    engineering_usability_score_mean: float
    schema_ok_rate: float


MARGIN = 56
PANEL_GAP = 36
FONT_FAMILY = "Arial, Helvetica, sans-serif"


def load_rows(path: str) -> list[Row]:
    rows: list[Row] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        for record in reader:
            rows.append(
                Row(
                    dataset=record["dataset"],
                    repair_level=int(record["repair_level"]),
                    eae_triplet_f1=float(record["eae_triplet_f1"]),
                    full_relaxed_f1=float(record["full_relaxed_f1"]),
                    engineering_usability_score_mean=float(record["engineering_usability_score_mean"]),
                    schema_ok_rate=float(record["schema_ok_rate"]),
                )
            )
    return rows


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def level_groups(rows: list[Row]) -> dict[int, list[Row]]:
    grouped: dict[int, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row.repair_level].append(row)
    return dict(sorted(grouped.items()))


def dataset_groups(rows: list[Row]) -> dict[str, list[Row]]:
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row.dataset].append(row)
    return {name: sorted(items, key=lambda item: item.repair_level) for name, items in sorted(grouped.items())}


def macro_curve(rows: list[Row]) -> dict[int, dict[str, float]]:
    grouped = level_groups(rows)
    return {
        level: {
            "eae_triplet_f1": mean(item.eae_triplet_f1 for item in items),
            "full_relaxed_f1": mean(item.full_relaxed_f1 for item in items),
            "engineering_usability_score_mean": mean(item.engineering_usability_score_mean for item in items),
            "schema_ok_rate": mean(item.schema_ok_rate for item in items),
        }
        for level, items in grouped.items()
    }


def svg_header(width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#f8f6f1"/>',
    ]


def svg_footer() -> list[str]:
    return ["</svg>"]


def text(x: float, y: float, value: str, size: int = 14, weight: str = "normal", anchor: str = "start", fill: str = "#1f2933") -> str:
    return (
        f'<text x="{x}" y="{y}" font-family="{FONT_FAMILY}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{escape_xml(value)}</text>'
    )


def line(x1: float, y1: float, x2: float, y2: float, stroke: str = "#98a2b3", width: float = 1.0, dash: str = "") -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{width}"{dash_attr}/>'


def rect(x: float, y: float, width: float, height: float, fill: str = "none", stroke: str = "#d0d5dd", stroke_width: float = 1.0, rx: float = 0) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
    )


def polyline(points: list[tuple[float, float]], stroke: str, width: float = 2.5) -> str:
    point_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polyline fill="none" stroke="{stroke}" stroke-width="{width}" points="{point_str}"/>'


def circle(cx: float, cy: float, r: float, fill: str) -> str:
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>'


def escape_xml(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def project_x(level: int, x0: float, width: float, min_level: int = 0, max_level: int = 4) -> float:
    if max_level == min_level:
        return x0 + width / 2
    return x0 + (level - min_level) * width / (max_level - min_level)


def project_value_x(value: float, x0: float, width: float, min_value: float, max_value: float) -> float:
    if max_value == min_value:
        return x0 + width / 2
    ratio = (value - min_value) / (max_value - min_value)
    return x0 + ratio * width


def project_y(value: float, y0: float, height: float, min_value: float, max_value: float) -> float:
    if max_value == min_value:
        return y0 + height / 2
    ratio = (value - min_value) / (max_value - min_value)
    return y0 + height - ratio * height


def draw_axes(elements: list[str], x0: float, y0: float, width: float, height: float, y_ticks: list[float], y_labels: list[str], title: str, y_axis_label: str = "") -> None:
    elements.append(rect(x0, y0, width, height, fill="#fffdf8", stroke="#d0d5dd", stroke_width=1.2, rx=10))
    elements.append(text(x0 + 8, y0 - 14, title, size=16, weight="bold"))
    elements.append(line(x0, y0 + height, x0 + width, y0 + height, stroke="#667085", width=1.2))
    elements.append(line(x0, y0, x0, y0 + height, stroke="#667085", width=1.2))
    for tick, label in zip(y_ticks, y_labels):
        y = project_y(tick, y0, height, min(y_ticks), max(y_ticks))
        elements.append(line(x0, y, x0 + width, y, stroke="#eaecf0", width=1.0))
        elements.append(text(x0 - 8, y + 5, label, size=12, anchor="end", fill="#475467"))
    for level in range(5):
        x = project_x(level, x0, width)
        elements.append(line(x, y0 + height, x, y0 + height + 6, stroke="#667085", width=1.2))
        elements.append(text(x, y0 + height + 24, f"L{level}", size=12, anchor="middle", fill="#475467"))
    elements.append(text(x0 + width / 2, y0 + height + 44, "Repair Level", size=13, anchor="middle", fill="#344054"))
    if y_axis_label:
        elements.append(
            f'<text x="{x0 - 42}" y="{y0 + height / 2}" font-family="{FONT_FAMILY}" font-size="13" '
            f'fill="#344054" text-anchor="middle" transform="rotate(-90 {x0 - 42},{y0 + height / 2})">{escape_xml(y_axis_label)}</text>'
        )


def draw_right_axis(elements: list[str], x0: float, y0: float, width: float, height: float, min_value: float, max_value: float, ticks: list[float], labels: list[str], axis_label: str) -> None:
    x = x0 + width
    elements.append(line(x, y0, x, y0 + height, stroke="#667085", width=1.2))
    for tick, label in zip(ticks, labels):
        y = project_y(tick, y0, height, min_value, max_value)
        elements.append(line(x - 6, y, x, y, stroke="#667085", width=1.0))
        elements.append(text(x + 8, y + 5, label, size=12, fill="#475467"))
    elements.append(
        f'<text x="{x0 + width + 42}" y="{y0 + height / 2}" font-family="{FONT_FAMILY}" font-size="13" '
        f'fill="#344054" text-anchor="middle" transform="rotate(90 {x0 + width + 42},{y0 + height / 2})">{escape_xml(axis_label)}</text>'
    )


def draw_legend(elements: list[str], x: float, y: float, items: list[tuple[str, str]]) -> None:
    box_w = 210
    box_h = 24 + len(items) * 22
    elements.append(rect(x, y, box_w, box_h, fill="#fffdf8", stroke="#d0d5dd", stroke_width=1.0, rx=8))
    elements.append(text(x + 12, y + 18, "Legend", size=13, weight="bold"))
    for idx, (label, color) in enumerate(items):
        row_y = y + 38 + idx * 22
        elements.append(line(x + 12, row_y - 4, x + 34, row_y - 4, stroke=color, width=2.5))
        elements.append(circle(x + 23, row_y - 4, 3.5, color))
        elements.append(text(x + 42, row_y, label, size=12))


def rows_at_level(rows: list[Row], level: int) -> list[Row]:
    return sorted((row for row in rows if row.repair_level == level), key=lambda item: item.dataset)


def metric_value(row: Row, metric: str) -> float:
    return getattr(row, metric)


def ranks_by_metric(rows: list[Row], metric: str) -> dict[str, int]:
    ordered = sorted(rows, key=lambda item: metric_value(item, metric), reverse=True)
    return {item.dataset: index for index, item in enumerate(ordered, start=1)}


def render_overview(rows: list[Row], output_path: str) -> None:
    curve = macro_curve(rows)
    width = 1180
    height = 520
    panel_w = 460
    panel_h = 320
    x_left = MARGIN + 20
    y_top = 110
    x_right = x_left + panel_w + PANEL_GAP + 60

    colors = {
        "eae": "#b42318",
        "relaxed": "#175cd3",
        "schema": "#027a48",
        "usability": "#b54708",
    }

    elements = svg_header(width, height)
    elements.append(text(44, 44, "Repair-Level Curves for E1 Zero-Shot Diagnostics", size=24, weight="bold"))
    elements.append(text(44, 70, "Macro average across 10 datasets. Level 0 is raw output; Levels 1-4 add deterministic repair.", size=14, fill="#475467"))

    f1_ticks = [0.0, 0.1, 0.2, 0.3, 0.4]
    draw_axes(elements, x_left, y_top, panel_w, panel_h, f1_ticks, [f"{tick:.1f}" for tick in f1_ticks], "Effectiveness Curves", "F1")

    eae_points = [(project_x(level, x_left, panel_w), project_y(values["eae_triplet_f1"], y_top, panel_h, 0.0, 0.4)) for level, values in curve.items()]
    relaxed_points = [(project_x(level, x_left, panel_w), project_y(values["full_relaxed_f1"], y_top, panel_h, 0.0, 0.4)) for level, values in curve.items()]
    elements.append(polyline(eae_points, colors["eae"]))
    elements.append(polyline(relaxed_points, colors["relaxed"]))
    for point in eae_points:
        elements.append(circle(point[0], point[1], 4, colors["eae"]))
    for point in relaxed_points:
        elements.append(circle(point[0], point[1], 4, colors["relaxed"]))

    schema_ticks = [0.80, 0.85, 0.90, 0.95, 1.00]
    draw_axes(elements, x_right, y_top, panel_w, panel_h, schema_ticks, [f"{tick:.2f}" for tick in schema_ticks], "Engineering Curves", "Schema OK Rate")
    usability_ticks = [0.0, 15.0, 30.0, 45.0]
    draw_right_axis(elements, x_right, y_top, panel_w, panel_h, 0.0, 45.0, usability_ticks, [f"{tick:.0f}" for tick in usability_ticks], "Usability Score")

    schema_points = [(project_x(level, x_right, panel_w), project_y(values["schema_ok_rate"], y_top, panel_h, 0.80, 1.00)) for level, values in curve.items()]
    usability_points = [
        (project_x(level, x_right, panel_w), project_y(values["engineering_usability_score_mean"], y_top, panel_h, 0.0, 45.0))
        for level, values in curve.items()
    ]
    elements.append(polyline(schema_points, colors["schema"]))
    elements.append(polyline(usability_points, colors["usability"]))
    for point in schema_points:
        elements.append(circle(point[0], point[1], 4, colors["schema"]))
    for point in usability_points:
        elements.append(circle(point[0], point[1], 4, colors["usability"]))

    draw_legend(
        elements,
        width - 270,
        86,
        [
            ("EAE triplet F1", colors["eae"]),
            ("Full relaxed F1", colors["relaxed"]),
            ("Schema OK rate", colors["schema"]),
            ("Usability score", colors["usability"]),
        ],
    )
    elements.extend(svg_footer())
    with open(output_path, "w", encoding="utf-8") as file_obj:
        file_obj.write("\n".join(elements))


def draw_scatter_panel(
    elements: list[str],
    panel_x: float,
    panel_y: float,
    panel_w: float,
    panel_h: float,
    rows: list[Row],
    level: int,
    metric: str,
    title: str,
    x_axis_label: str,
) -> None:
    elements.append(rect(panel_x, panel_y, panel_w, panel_h, fill="#fffdf8", stroke="#d0d5dd", stroke_width=1.2, rx=10))
    elements.append(text(panel_x + 10, panel_y - 14, title, size=16, weight="bold"))

    plot_x = panel_x + 64
    plot_y = panel_y + 28
    plot_w = panel_w - 102
    plot_h = panel_h - 76
    x_min = 0.0
    x_max = max(0.5, max(metric_value(row, metric) for row in rows) * 1.08)
    y_min = 0.0
    y_max = max(50.0, max(row.engineering_usability_score_mean for row in rows) * 1.08)

    elements.append(line(plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h, stroke="#667085", width=1.2))
    elements.append(line(plot_x, plot_y, plot_x, plot_y + plot_h, stroke="#667085", width=1.2))

    x_ticks = [round(x_max * fraction, 2) for fraction in (0.0, 0.25, 0.5, 0.75, 1.0)]
    y_ticks = [0.0, round(y_max * 0.25, 1), round(y_max * 0.5, 1), round(y_max * 0.75, 1), round(y_max, 1)]
    for tick in x_ticks:
        x = project_value_x(tick, plot_x, plot_w, x_min, x_max)
        elements.append(line(x, plot_y, x, plot_y + plot_h, stroke="#eaecf0", width=1.0))
        elements.append(text(x, plot_y + plot_h + 22, f"{tick:.2f}", size=11, anchor="middle", fill="#475467"))
    for tick in y_ticks:
        y = project_y(tick, plot_y, plot_h, y_min, y_max)
        elements.append(line(plot_x, y, plot_x + plot_w, y, stroke="#eaecf0", width=1.0))
        elements.append(text(plot_x - 8, y + 4, f"{tick:.0f}", size=11, anchor="end", fill="#475467"))

    elements.append(text(plot_x + plot_w / 2, plot_y + plot_h + 42, x_axis_label, size=13, anchor="middle", fill="#344054"))
    elements.append(
        f'<text x="{plot_x - 44}" y="{plot_y + plot_h / 2}" font-family="{FONT_FAMILY}" font-size="13" '
        f'fill="#344054" text-anchor="middle" transform="rotate(-90 {plot_x - 44},{plot_y + plot_h / 2})">Engineering Usability Score</text>'
    )
    elements.append(text(plot_x + plot_w - 4, plot_y - 6, f"Level {level}", size=12, anchor="end", fill="#475467"))

    point_color = "#175cd3"
    label_color = "#344054"
    for index, row in enumerate(sorted(rows, key=lambda item: metric_value(item, metric), reverse=True)):
        x = project_value_x(metric_value(row, metric), plot_x, plot_w, x_min, x_max)
        y = project_y(row.engineering_usability_score_mean, plot_y, plot_h, y_min, y_max)
        elements.append(circle(x, y, 4.2, point_color))
        dx = 6 if index % 2 == 0 else -6
        anchor = "start" if dx > 0 else "end"
        dy = -6 if index % 3 == 0 else 12
        elements.append(text(x + dx, y + dy, row.dataset, size=11, anchor=anchor, fill=label_color))


def render_f1_vs_usability_scatter(rows: list[Row], output_path: str) -> None:
    width = 1260
    height = 560
    panel_w = 560
    panel_h = 380
    gap = 48
    x_left = 40
    x_right = x_left + panel_w + gap
    y_top = 116

    level0_rows = rows_at_level(rows, 0)
    level4_rows = rows_at_level(rows, 4)

    elements = svg_header(width, height)
    elements.append(text(40, 42, "F1 vs Repair Score Across Datasets", size=24, weight="bold"))
    elements.append(
        text(
            40,
            68,
            "Scatter plot of EAE triplet F1 against engineering usability score. Reversals appear when a dataset is farther right but lower on the chart.",
            size=14,
            fill="#475467",
        )
    )

    draw_scatter_panel(
        elements,
        x_left,
        y_top,
        panel_w,
        panel_h,
        level0_rows,
        0,
        "eae_triplet_f1",
        "Raw Output",
        "EAE Triplet F1",
    )
    draw_scatter_panel(
        elements,
        x_right,
        y_top,
        panel_w,
        panel_h,
        level4_rows,
        4,
        "eae_triplet_f1",
        "After Level-4 Repair",
        "EAE Triplet F1",
    )
    elements.extend(svg_footer())
    with open(output_path, "w", encoding="utf-8") as file_obj:
        file_obj.write("\n".join(elements))


def draw_rank_panel(
    elements: list[str],
    panel_x: float,
    panel_y: float,
    panel_w: float,
    panel_h: float,
    rows: list[Row],
    level: int,
    metric: str,
    title: str,
) -> None:
    datasets = [row.dataset for row in rows]
    f1_ranks = ranks_by_metric(rows, metric)
    usability_ranks = ranks_by_metric(rows, "engineering_usability_score_mean")
    max_rank = len(rows)

    elements.append(rect(panel_x, panel_y, panel_w, panel_h, fill="#fffdf8", stroke="#d0d5dd", stroke_width=1.2, rx=10))
    elements.append(text(panel_x + 10, panel_y - 14, title, size=16, weight="bold"))

    left_x = panel_x + 120
    right_x = panel_x + panel_w - 120
    axis_top = panel_y + 34
    axis_h = panel_h - 72

    elements.append(line(left_x, axis_top, left_x, axis_top + axis_h, stroke="#667085", width=1.2))
    elements.append(line(right_x, axis_top, right_x, axis_top + axis_h, stroke="#667085", width=1.2))
    elements.append(text(left_x, axis_top - 12, "F1 Rank", size=13, weight="bold", anchor="middle"))
    elements.append(text(right_x, axis_top - 12, "Repair Score Rank", size=13, weight="bold", anchor="middle"))
    elements.append(text(panel_x + panel_w - 8, panel_y + panel_h - 10, f"Level {level}", size=12, anchor="end", fill="#475467"))

    for rank in range(1, max_rank + 1):
        y = project_y(float(rank), axis_top, axis_h, 1.0, float(max_rank))
        elements.append(line(left_x - 8, y, right_x + 8, y, stroke="#f2f4f7", width=1.0))
        elements.append(text(left_x - 14, y + 4, str(rank), size=11, anchor="end", fill="#475467"))
        elements.append(text(right_x + 14, y + 4, str(rank), size=11, fill="#475467"))

    ordered = sorted(datasets, key=lambda dataset: (f1_ranks[dataset] + usability_ranks[dataset], f1_ranks[dataset]))
    palette = [
        "#175cd3",
        "#027a48",
        "#b42318",
        "#7a2e0b",
        "#6941c6",
        "#0e7090",
        "#b54708",
        "#667085",
        "#344054",
        "#12b76a",
    ]

    for index, dataset in enumerate(ordered):
        color = palette[index % len(palette)]
        f1_y = project_y(float(f1_ranks[dataset]), axis_top, axis_h, 1.0, float(max_rank))
        usability_y = project_y(float(usability_ranks[dataset]), axis_top, axis_h, 1.0, float(max_rank))
        elements.append(line(left_x, f1_y, right_x, usability_y, stroke=color, width=2.0))
        elements.append(circle(left_x, f1_y, 4.0, color))
        elements.append(circle(right_x, usability_y, 4.0, color))
        label_y = (f1_y + usability_y) / 2 + (6 if index % 2 == 0 else -6)
        elements.append(text((left_x + right_x) / 2, label_y, dataset, size=11, anchor="middle", fill=color))


def render_f1_vs_usability_rank(rows: list[Row], output_path: str) -> None:
    width = 1260
    height = 620
    panel_w = 560
    panel_h = 440
    gap = 48
    x_left = 40
    x_right = x_left + panel_w + gap
    y_top = 122

    elements = svg_header(width, height)
    elements.append(text(40, 42, "Rank Reversal Between F1 and Repair Score", size=24, weight="bold"))
    elements.append(
        text(
            40,
            68,
            "Each line connects a dataset's rank under EAE triplet F1 and engineering usability score. Steeper lines indicate stronger reversal.",
            size=14,
            fill="#475467",
        )
    )

    draw_rank_panel(elements, x_left, y_top, panel_w, panel_h, rows_at_level(rows, 0), 0, "eae_triplet_f1", "Raw Output")
    draw_rank_panel(elements, x_right, y_top, panel_w, panel_h, rows_at_level(rows, 4), 4, "eae_triplet_f1", "After Level-4 Repair")
    elements.extend(svg_footer())
    with open(output_path, "w", encoding="utf-8") as file_obj:
        file_obj.write("\n".join(elements))


def render_dataset_small_multiples(rows: list[Row], output_path: str) -> None:
    grouped = dataset_groups(rows)
    datasets = list(grouped.keys())
    cols = 2
    rows_n = (len(datasets) + cols - 1) // cols
    cell_w = 520
    cell_h = 210
    width = cols * cell_w + (cols + 1) * 22
    height = rows_n * cell_h + (rows_n + 1) * 24 + 56
    colors = {"eae": "#b42318", "relaxed": "#175cd3"}

    elements = svg_header(width, height)
    elements.append(text(24, 34, "Per-Dataset Repair Curves", size=24, weight="bold"))
    elements.append(text(24, 56, "Each panel shows how F1 changes from raw output (L0) to repaired output (L4).", size=14, fill="#475467"))

    for idx, dataset in enumerate(datasets):
        col = idx % cols
        row = idx // cols
        x0 = 22 + col * cell_w
        y0 = 78 + row * cell_h
        panel_x = x0 + 42
        panel_y = y0 + 30
        panel_w = cell_w - 96
        panel_h = cell_h - 82
        data = grouped[dataset]
        max_value = max(max(item.eae_triplet_f1, item.full_relaxed_f1) for item in data)
        y_max = max(0.1, min(1.0, max_value * 1.15))
        y_ticks = [0.0, round(y_max / 2, 2), round(y_max, 2)]
        draw_axes(elements, panel_x, panel_y, panel_w, panel_h, y_ticks, [f"{tick:.2f}" for tick in y_ticks], dataset, "F1")

        eae_points = [(project_x(item.repair_level, panel_x, panel_w), project_y(item.eae_triplet_f1, panel_y, panel_h, 0.0, y_max)) for item in data]
        relaxed_points = [(project_x(item.repair_level, panel_x, panel_w), project_y(item.full_relaxed_f1, panel_y, panel_h, 0.0, y_max)) for item in data]
        elements.append(polyline(eae_points, colors["eae"], width=2.2))
        elements.append(polyline(relaxed_points, colors["relaxed"], width=2.2))
        for point in eae_points:
            elements.append(circle(point[0], point[1], 3.5, colors["eae"]))
        for point in relaxed_points:
            elements.append(circle(point[0], point[1], 3.5, colors["relaxed"]))

    draw_legend(elements, width - 210, 20, [("EAE triplet F1", colors["eae"]), ("Full relaxed F1", colors["relaxed"])])
    elements.extend(svg_footer())
    with open(output_path, "w", encoding="utf-8") as file_obj:
        file_obj.write("\n".join(elements))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render SVG figures from one eval report directory.")
    parser.add_argument(
        "--experiment-name",
        default="E1_diagnostic",
        help="Experiment name under outputs/, for example E1_diagnostic or E1_diagnostic_fewshot_completed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    report_dir = os.path.join(project_root, "outputs", args.experiment_name, "reports")
    figure_dir = os.path.join(report_dir, "figures")
    ensure_dir(figure_dir)

    rows = load_rows(os.path.join(report_dir, "fig_repair_curve.csv"))
    render_overview(rows, os.path.join(figure_dir, "repair_curves_overview.svg"))
    render_dataset_small_multiples(rows, os.path.join(figure_dir, "repair_curves_by_dataset.svg"))
    render_f1_vs_usability_scatter(rows, os.path.join(figure_dir, "f1_vs_repair_score_scatter.svg"))
    render_f1_vs_usability_rank(rows, os.path.join(figure_dir, "f1_vs_repair_score_rank.svg"))
    print(os.path.join(figure_dir, "repair_curves_overview.svg"))
    print(os.path.join(figure_dir, "repair_curves_by_dataset.svg"))
    print(os.path.join(figure_dir, "f1_vs_repair_score_scatter.svg"))
    print(os.path.join(figure_dir, "f1_vs_repair_score_rank.svg"))


if __name__ == "__main__":
    main()
