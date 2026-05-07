"""Top-level pipeline orchestration."""

from __future__ import annotations

from collections.abc import Callable

from l4ee.core.config import ExperimentConfig
from l4ee.core.logging_utils import append_run_all_log
from l4ee.dedup.runner import run_dedup
from l4ee.metrics.runner import run_evaluate
from l4ee.normalize.runner import run_normalize
from l4ee.report.runner import run_report
from l4ee.repair.runner import run_repair
from l4ee.slices.runner import run_slices
from l4ee.stability.runner import run_stability
from l4ee.taxonomy.runner import run_taxonomy
from l4ee.validate.runner import run_validate


StageFn = Callable[[ExperimentConfig], None]


STAGES: dict[str, StageFn] = {
    "normalize": run_normalize,
    "validate": run_validate,
    "repair": run_repair,
    "dedup": run_dedup,
    "evaluate": run_evaluate,
    "taxonomy": run_taxonomy,
    "slices": run_slices,
    "stability": run_stability,
    "report": run_report,
}


def run_stage(config: ExperimentConfig, stage: str) -> None:
    """Run a named stage."""

    STAGES[stage](config)


def run_all(config: ExperimentConfig) -> None:
    """Run the full pipeline in stage order."""

    for stage in ("normalize", "validate", "repair", "dedup", "evaluate", "taxonomy", "slices", "stability", "report"):
        append_run_all_log(config, f"START {stage}")
        run_stage(config, stage)
        append_run_all_log(config, f"END {stage}")
