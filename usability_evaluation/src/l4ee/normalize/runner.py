"""Normalization stage."""

from __future__ import annotations

from l4ee.core.config import ExperimentConfig
from l4ee.core.logging_utils import get_logger
from l4ee.core.paths import stage_dir
from l4ee.io.files import write_json, write_jsonl
from l4ee.io.loaders import load_dataset_schema, load_gold_documents, load_predictions


def run_normalize(config: ExperimentConfig) -> None:
    """Normalize gold and prediction inputs for every configured dataset."""

    logger = get_logger(config, "normalize")
    for dataset_name, dataset_config in config.dataset_configs.items():
        schema = load_dataset_schema(config, dataset_config)
        gold_docs = load_gold_documents(config, dataset_config, schema)

        dataset_out = stage_dir(config, "normalized", dataset=dataset_name)
        write_json(dataset_out / "schema.json", schema.to_dict())
        write_jsonl(dataset_out / "normalized_gold.jsonl", [document.to_dict() for document in gold_docs])
        logger.info("normalized gold dataset=%s docs=%s", dataset_name, len(gold_docs))

        for prediction_source in dataset_config.predictions:
            predictions = load_predictions(config, dataset_config, prediction_source)
            run_out = stage_dir(
                config,
                "normalized",
                dataset=dataset_name,
                model=prediction_source.model,
                method=prediction_source.method,
                run_id=prediction_source.run_id,
            )
            write_jsonl(run_out / "normalized_pred.jsonl", [prediction.to_dict() for prediction in predictions])
            write_json(
                run_out / "source_meta.json",
                {
                    "dataset": dataset_name,
                    "model": prediction_source.model,
                    "method": prediction_source.method,
                    "run_id": prediction_source.run_id,
                    "format": prediction_source.format,
                    "path": prediction_source.path,
                    "records": len(predictions),
                },
            )
            logger.info(
                "normalized predictions dataset=%s model=%s method=%s run_id=%s docs=%s",
                dataset_name,
                prediction_source.model,
                prediction_source.method,
                prediction_source.run_id,
                len(predictions),
            )
