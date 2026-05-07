"""Slice analysis stage."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from l4ee.core.config import ExperimentConfig
from l4ee.core.logging_utils import get_logger
from l4ee.core.paths import stage_dir
from l4ee.io.files import iter_jsonl, write_csv
from l4ee.stats.bootstrap import precision_recall_f1


JsonDict = dict[str, Any]


def _bucket_numeric(value: int, cutoffs: list[int]) -> str:
    last = None
    for cutoff in cutoffs:
        if value <= cutoff:
            return f"<={cutoff}" if last is None else f"{last + 1}-{cutoff}"
        last = cutoff
    return f">{cutoffs[-1]}" if cutoffs else str(value)


def _aggregate_bucket(rows: list[JsonDict]) -> JsonDict:
    counts: Counter[str] = Counter()
    for row in rows:
        for key in (
            "ed_multiset_tp",
            "ed_multiset_fp",
            "ed_multiset_fn",
            "eae_triplet_tp",
            "eae_triplet_fp",
            "eae_triplet_fn",
            "full_relaxed_tp",
            "full_relaxed_fp",
            "full_relaxed_fn",
        ):
            counts[key] += int(row.get(key, 0))
    return {
        "docs": len(rows),
        "parse_ok_rate": sum(int(row.get("parse_ok", False)) for row in rows) / len(rows) if rows else 0.0,
        "schema_ok_rate": sum(int(row.get("repair_schema_ok", row.get("schema_ok", False))) for row in rows) / len(rows) if rows else 0.0,
        "truncation_rate": sum(int(row.get("truncated", False)) for row in rows) / len(rows) if rows else 0.0,
        "fp_events_per_doc": sum(len(row.get("unmatched_pred_indices", [])) for row in rows) / len(rows) if rows else 0.0,
        "avg_missing_args": sum(len(row.get("missing_args", [])) for row in rows) / len(rows) if rows else 0.0,
        "ed_multiset_f1": precision_recall_f1(counts["ed_multiset_tp"], counts["ed_multiset_fp"], counts["ed_multiset_fn"])["f1"],
        "eae_triplet_f1": precision_recall_f1(counts["eae_triplet_tp"], counts["eae_triplet_fp"], counts["eae_triplet_fn"])["f1"],
        "full_relaxed_f1": precision_recall_f1(counts["full_relaxed_tp"], counts["full_relaxed_fp"], counts["full_relaxed_fn"])["f1"],
    }


def _tail_group_mapping(doc_rows: list[JsonDict], cutoffs: list[float]) -> dict[str, str]:
    type_counter: Counter[str] = Counter()
    for row in doc_rows:
        for event in row.get("gold_events", []):
            type_counter[str(event.get("event_type", ""))] += 1
    total = sum(type_counter.values()) or 1
    ordered = sorted(type_counter.items(), key=lambda item: (-item[1], item[0]))
    cumulative = 0.0
    mapping: dict[str, str] = {}
    labels = ["head", "mid", "tail"]
    for event_type, count in ordered:
        cumulative += count / total
        if cumulative <= cutoffs[0]:
            mapping[event_type] = labels[0]
        elif cumulative <= cutoffs[1]:
            mapping[event_type] = labels[1]
        else:
            mapping[event_type] = labels[2]
    return mapping


def run_slices(config: ExperimentConfig) -> None:
    """Compute length, density, and tail robustness slices."""

    logger = get_logger(config, "slices")
    levels = sorted(set(int(level) for level in config.repair.get("levels", [0, 1, 2, 3, 4])))
    length_cutoffs = [int(value) for value in config.slices.get("length_buckets", [256, 512, 1024])]
    density_cutoffs = [int(value) for value in config.slices.get("density_buckets", [1, 2, 5])]
    tail_split = [float(value) for value in config.slices.get("tail_split", [0.2, 0.6, 1.0])]

    for dataset_name, dataset_config in config.dataset_configs.items():
        for prediction_source in dataset_config.predictions:
            all_slice_rows: list[JsonDict] = []
            for level in levels:
                metrics_path = stage_dir(
                    config,
                    "evaluated",
                    dataset=dataset_name,
                    model=prediction_source.model,
                    method=prediction_source.method,
                    run_id=prediction_source.run_id,
                    level=level,
                ) / "doc_metrics.jsonl"
                if not metrics_path.exists():
                    continue
                doc_rows = list(iter_jsonl(metrics_path))

                length_groups: defaultdict[str, list[JsonDict]] = defaultdict(list)
                density_groups: defaultdict[str, list[JsonDict]] = defaultdict(list)
                for row in doc_rows:
                    length_groups[_bucket_numeric(len(str(row.get("text", ""))), length_cutoffs)].append(row)
                    density_groups[_bucket_numeric(int(row.get("gold_event_count", 0)), density_cutoffs)].append(row)

                length_rows = []
                for bucket, rows in sorted(length_groups.items()):
                    summary = _aggregate_bucket(rows)
                    length_rows.append({"repair_level": level, "bucket": bucket, **summary})
                    all_slice_rows.append({"dimension": "length", "repair_level": level, "bucket": bucket, **summary})

                density_rows = []
                for bucket, rows in sorted(density_groups.items()):
                    summary = _aggregate_bucket(rows)
                    density_rows.append({"repair_level": level, "bucket": bucket, **summary})
                    all_slice_rows.append({"dimension": "density", "repair_level": level, "bucket": bucket, **summary})

                tail_mapping = _tail_group_mapping(doc_rows, tail_split)
                per_type_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
                for row in doc_rows:
                    gold_types = Counter(event.get("event_type", "") for event in row.get("gold_events", []))
                    pred_types = Counter(event.get("event_type", "") for event in row.get("pred_events", []))
                    for event_type in set(gold_types) | set(pred_types):
                        per_type_counts[event_type]["tp"] += min(gold_types[event_type], pred_types[event_type])
                        per_type_counts[event_type]["fp"] += max(0, pred_types[event_type] - gold_types[event_type])
                        per_type_counts[event_type]["fn"] += max(0, gold_types[event_type] - pred_types[event_type])

                tail_rows = []
                grouped_scores: defaultdict[str, list[float]] = defaultdict(list)
                for event_type, counts in per_type_counts.items():
                    f1 = precision_recall_f1(counts["tp"], counts["fp"], counts["fn"])["f1"]
                    bucket = tail_mapping.get(event_type, "tail")
                    grouped_scores[bucket].append(f1)
                for bucket, scores in grouped_scores.items():
                    tail_rows.append(
                        {
                            "repair_level": level,
                            "bucket": bucket,
                            "per_type_f1_mean": sum(scores) / len(scores) if scores else 0.0,
                            "per_type_f1_var": (
                                sum((score - (sum(scores) / len(scores))) ** 2 for score in scores) / len(scores)
                                if scores
                                else 0.0
                            ),
                            "type_count": len(scores),
                        }
                    )
                    all_slice_rows.append({"dimension": "tail", **tail_rows[-1]})

                output_dir = stage_dir(
                    config,
                    "slices",
                    dataset=dataset_name,
                    model=prediction_source.model,
                    method=prediction_source.method,
                    run_id=prediction_source.run_id,
                    level=level,
                )
                write_csv(output_dir / "length_bucket_report.csv", length_rows)
                write_csv(output_dir / "density_bucket_report.csv", density_rows)
                write_csv(output_dir / "tail_robustness_report.csv", tail_rows)
                logger.info(
                    "slices dataset=%s model=%s method=%s run_id=%s level=%s docs=%s",
                    dataset_name,
                    prediction_source.model,
                    prediction_source.method,
                    prediction_source.run_id,
                    level,
                    len(doc_rows),
                )

            output_dir = stage_dir(
                config,
                "slices",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            )
            write_csv(output_dir / "slice_metrics.csv", all_slice_rows)
