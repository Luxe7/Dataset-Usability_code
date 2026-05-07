"""Reporting stage."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from l4ee.core.config import ExperimentConfig
from l4ee.core.logging_utils import get_logger
from l4ee.core.paths import experiment_root, stage_dir
from l4ee.io.files import iter_jsonl, write_csv, write_jsonl, write_tex_table


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run_report(config: ExperimentConfig) -> None:
    """Aggregate per-stage outputs into paper-friendly exports."""

    logger = get_logger(config, "report")
    levels = sorted(set(int(level) for level in config.repair.get("levels", [0, 1, 2, 3, 4])))
    highest_level = max(levels) if levels else 0
    report_dir = stage_dir(config, "reports")

    main_rows: list[dict[str, object]] = []
    structure_rows: list[dict[str, object]] = []
    taxonomy_rows: list[dict[str, object]] = []
    issue_rows: list[dict[str, object]] = []
    slice_rows: list[dict[str, object]] = []
    error_cases: list[dict[str, object]] = []
    fig_length_rows: list[dict[str, object]] = []
    fig_repair_rows: list[dict[str, object]] = []
    fig_confusion_rows: list[dict[str, object]] = []

    for dataset_name, dataset_config in config.dataset_configs.items():
        for prediction_source in dataset_config.predictions:
            evaluate_dir = stage_dir(
                config,
                "evaluated",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            )
            metrics_rows = _read_csv(evaluate_dir / "metrics_by_dataset_model.csv")
            if metrics_rows:
                main_rows.extend(metrics_rows)
                for row in metrics_rows:
                    fig_repair_rows.append(
                        {
                            "dataset": row.get("dataset", dataset_name),
                            "model": row.get("model", prediction_source.model),
                            "method": row.get("method", prediction_source.method),
                            "run_id": row.get("run_id", prediction_source.run_id),
                            "repair_level": row.get("repair_level", "0"),
                            "schema_ok_rate": row.get("schema_ok_rate", "0"),
                            "engineering_usability_score_mean": row.get("engineering_usability_score_mean", "100"),
                            "eae_triplet_f1": row.get("eae_triplet_f1", "0"),
                            "full_relaxed_f1": row.get("full_relaxed_f1", "0"),
                        }
                    )

            raw_metrics_path = evaluate_dir / "metrics_raw.json"
            repaired_metrics_path = evaluate_dir / f"metrics_repaired_level_{highest_level}.json"
            if raw_metrics_path.exists() and repaired_metrics_path.exists():
                raw_metrics = json.loads(raw_metrics_path.read_text(encoding="utf-8"))
                repaired_metrics = json.loads(repaired_metrics_path.read_text(encoding="utf-8"))
                structure_rows.append(
                    {
                        "dataset": dataset_name,
                        "model": prediction_source.model,
                        "method": prediction_source.method,
                        "run_id": prediction_source.run_id,
                        "raw_schema_ok_rate": raw_metrics.get("schema_ok_rate", 0.0),
                        "repaired_schema_ok_rate": repaired_metrics.get("schema_ok_rate", 0.0),
                        "raw_eae_triplet_f1": raw_metrics.get("eae_triplet_f1", 0.0),
                        "repaired_eae_triplet_f1": repaired_metrics.get("eae_triplet_f1", 0.0),
                        "raw_full_relaxed_f1": raw_metrics.get("full_relaxed_f1", 0.0),
                        "repaired_full_relaxed_f1": repaired_metrics.get("full_relaxed_f1", 0.0),
                        "raw_engineering_usability_score_mean": raw_metrics.get("engineering_usability_score_mean", 100.0),
                        "repaired_engineering_usability_score_mean": repaired_metrics.get("engineering_usability_score_mean", 100.0),
                        "repair_gain_schema_ok_rate": repaired_metrics.get("repair_gain", {}).get("schema_ok_rate", 0.0),
                        "repair_gain_eae_triplet_f1": repaired_metrics.get("repair_gain", {}).get("eae_triplet_f1", 0.0),
                        "repair_gain_engineering_usability_score_mean": (
                            repaired_metrics.get("engineering_usability_score_mean", 100.0) - raw_metrics.get("engineering_usability_score_mean", 100.0)
                        ),
                        "repair_cost_avg": repaired_metrics.get("repair_cost_avg", 0.0),
                    }
                )

            taxonomy_dir = stage_dir(
                config,
                "taxonomy",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
                level=highest_level,
            )
            summary_path = taxonomy_dir / "taxonomy_summary.json"
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                row = {
                    "dataset": dataset_name,
                    "model": prediction_source.model,
                    "method": prediction_source.method,
                    "run_id": prediction_source.run_id,
                    "repair_level": highest_level,
                }
                row.update(summary.get("tag_frequency", {}))
                taxonomy_rows.append(row)
            if (taxonomy_dir / "error_cases.jsonl").exists():
                error_cases.extend(list(iter_jsonl(taxonomy_dir / "error_cases.jsonl")))
            if (taxonomy_dir / "confusion_matrix.csv").exists():
                fig_confusion_rows.extend(_read_csv(taxonomy_dir / "confusion_matrix.csv"))

            issue_summary_path = stage_dir(
                config,
                "evaluated",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
                level=highest_level,
            ) / "issue_code_summary.csv"
            if issue_summary_path.exists():
                issue_rows.extend(_read_csv(issue_summary_path))

            slices_dir = stage_dir(
                config,
                "slices",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            )
            if (slices_dir / "slice_metrics.csv").exists():
                slice_rows.extend(_read_csv(slices_dir / "slice_metrics.csv"))
            highest_slice_dir = stage_dir(
                config,
                "slices",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
                level=highest_level,
            )
            if (highest_slice_dir / "length_bucket_report.csv").exists():
                fig_length_rows.extend(_read_csv(highest_slice_dir / "length_bucket_report.csv"))

    stability_dir = stage_dir(config, "stability")
    stability_rows = _read_csv(stability_dir / "stability_summary.csv")
    fig_stability_rows = json.loads((stability_dir / "jaccard_distribution.json").read_text(encoding="utf-8")) if (stability_dir / "jaccard_distribution.json").exists() else []

    write_csv(report_dir / "main_results.csv", main_rows)
    write_csv(report_dir / "structure_repair_table.csv", structure_rows)
    write_csv(report_dir / "taxonomy_table.csv", taxonomy_rows)
    write_csv(report_dir / "issue_table.csv", issue_rows)
    write_csv(report_dir / "slice_table.csv", slice_rows)
    write_csv(report_dir / "stability_table.csv", stability_rows)
    write_jsonl(report_dir / "error_cases.jsonl", sorted(error_cases, key=lambda item: (-int(item.get("impact_score", 0)), item.get("doc_id", ""))))

    write_tex_table(
        report_dir / "main_results.tex",
        main_rows,
        ["dataset", "model", "method", "run_id", "repair_level", "schema_ok_rate", "engineering_usability_score_mean", "eae_triplet_f1", "full_relaxed_f1"],
    )
    write_tex_table(
        report_dir / "structure_repair_table.tex",
        structure_rows,
        [
            "dataset",
            "model",
            "method",
            "run_id",
            "raw_schema_ok_rate",
            "repaired_schema_ok_rate",
            "raw_engineering_usability_score_mean",
            "repaired_engineering_usability_score_mean",
            "repair_gain_eae_triplet_f1",
            "repair_gain_engineering_usability_score_mean",
            "repair_cost_avg",
        ],
    )
    write_tex_table(
        report_dir / "taxonomy_table.tex",
        taxonomy_rows,
        ["dataset", "model", "method", "run_id", "repair_level", "parse failure", "schema violation", "missing event", "missing argument", "spurious argument", "event type confusion"],
    )

    write_csv(report_dir / "fig_length_curve.csv", fig_length_rows)
    write_csv(report_dir / "fig_repair_curve.csv", fig_repair_rows)
    write_csv(report_dir / "fig_confusion_matrix.csv", fig_confusion_rows)
    write_csv(report_dir / "fig_stability_jaccard.csv", fig_stability_rows)

    appendix_lines = ["# Appendix Cases", ""]
    for case in sorted(error_cases, key=lambda item: (-int(item.get("impact_score", 0)), item.get("doc_id", "")))[:20]:
        appendix_lines.extend(
            [
                f"## {case.get('doc_id', '')}",
                f"- Tags: {', '.join(case.get('error_tags', []))}",
                f"- Impact: {case.get('impact_score', 0)}",
                "",
                "### Text",
                str(case.get("text", "")),
                "",
                "### Gold",
                json.dumps(case.get("gold", []), ensure_ascii=False, indent=2),
                "",
                "### Prediction (Repaired)",
                json.dumps(case.get("pred_repaired", {}), ensure_ascii=False, indent=2),
                "",
            ]
        )
    (report_dir / "appendix_cases.md").write_text("\n".join(appendix_lines), encoding="utf-8")

    summary_lines = [
        "# 实验结论摘要",
        "",
        f"- 实验名: {config.experiment_name}",
        f"- 主结果行数: {len(main_rows)}",
        f"- 结构修复行数: {len(structure_rows)}",
        f"- Taxonomy 行数: {len(taxonomy_rows)}",
        f"- Slice 行数: {len(slice_rows)}",
        f"- Stability 行数: {len(stability_rows)}",
        "",
        "详见本目录下的 CSV / JSONL / TEX 输出。",
    ]
    (report_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    logger.info("report main_rows=%s taxonomy_rows=%s cases=%s", len(main_rows), len(taxonomy_rows), len(error_cases))
