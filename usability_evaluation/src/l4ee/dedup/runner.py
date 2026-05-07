"""Deduplication stage."""

from __future__ import annotations

from l4ee.core.config import ExperimentConfig
from l4ee.core.logging_utils import get_logger
from l4ee.core.paths import stage_dir
from l4ee.io.files import iter_jsonl, write_json, write_jsonl


def run_dedup(config: ExperimentConfig) -> None:
    """Materialize before/after dedup artifacts from repair level 3 and 4 outputs."""

    logger = get_logger(config, "dedup")
    for dataset_name, dataset_config in config.dataset_configs.items():
        for prediction_source in dataset_config.predictions:
            repaired_out = stage_dir(
                config,
                "repaired",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            )
            before_path = repaired_out / "repaired_level_3.jsonl"
            after_path = repaired_out / "repaired_level_4.jsonl"
            before_rows = list(iter_jsonl(before_path)) if before_path.exists() else []
            after_rows = list(iter_jsonl(after_path)) if after_path.exists() else before_rows

            output_dir = stage_dir(
                config,
                "dedup",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            )
            write_jsonl(output_dir / "pred_before_dedup.jsonl", before_rows)
            write_jsonl(output_dir / "pred_after_dedup.jsonl", after_rows)

            before_events = sum(len((row.get("repaired_output") or {}).get("events", [])) for row in before_rows)
            after_events = sum(len((row.get("repaired_output") or {}).get("events", [])) for row in after_rows)
            removed = max(0, before_events - after_events)
            duplicate_events = sum(int(row.get("duplicate_event_count", 0)) for row in after_rows)
            duplicate_arguments = sum(int(row.get("duplicate_argument_count", 0)) for row in after_rows)
            summary = {
                "dataset": dataset_name,
                "model": prediction_source.model,
                "method": prediction_source.method,
                "run_id": prediction_source.run_id,
                "docs": len(after_rows),
                "duplicate_event_ratio": duplicate_events / after_events if after_events else 0.0,
                "duplicate_argument_ratio": duplicate_arguments / max(1, sum(
                    len(event.get("arguments", []))
                    for row in after_rows
                    for event in (row.get("repaired_output") or {}).get("events", [])
                )),
                "events_removed_by_dedup": removed,
            }
            write_json(output_dir / "dedup_summary.json", summary)
            logger.info(
                "dedup dataset=%s model=%s method=%s run_id=%s docs=%s duplicate_event_ratio=%.4f",
                dataset_name,
                prediction_source.model,
                prediction_source.method,
                prediction_source.run_id,
                len(after_rows),
                summary["duplicate_event_ratio"],
            )
