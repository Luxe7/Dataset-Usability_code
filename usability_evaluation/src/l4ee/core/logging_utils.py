"""Logger setup helpers."""

from __future__ import annotations

import logging

from l4ee.core.config import ExperimentConfig
from l4ee.core.paths import logs_dir


def get_logger(config: ExperimentConfig, stage: str) -> logging.Logger:
    """Create or reuse a stage logger writing to a stable file."""

    logger_name = f"l4ee.{stage}"
    logger = logging.getLogger(logger_name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False

    log_file = logs_dir(config) / f"{stage}.log"
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def append_run_all_log(config: ExperimentConfig, message: str) -> None:
    """Append a line to the run-all log."""

    log_path = logs_dir(config) / "run_all.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{message}\n")
