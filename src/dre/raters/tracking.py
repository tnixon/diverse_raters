"""MLflow edge: log one rater's config, inputs, metrics and model, and register the model."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlflow

from dre.data import COMMENT_PARTITIONS, JIGSAW_VALIDATION, RegisteredDataset
from dre.data.registration import log_table_input, require_git_commit
from dre.raters.config import RaterConfig, RaterSpec
from dre.settings import Settings

if TYPE_CHECKING:
    from pyspark.sql import SparkSession

# The table a rater trains on and the table it is measured on are logged under these contexts.
TRAINING_CONTEXT = "training"
VALIDATION_CONTEXT = "validation"
PARTITIONS_CONTEXT = "partitions"


def _input_datasets(settings: Settings, config: RaterConfig) -> list[RegisteredDataset]:
    curated = settings.schemas.curated
    datasets = [
        RegisteredDataset(curated, config.table, TRAINING_CONTEXT, ""),
        RegisteredDataset(curated, JIGSAW_VALIDATION, VALIDATION_CONTEXT, ""),
    ]
    if config.partitions is not None:
        datasets.append(RegisteredDataset(curated, COMMENT_PARTITIONS, PARTITIONS_CONTEXT, ""))
    return datasets


def log_rater_run(
    spark: SparkSession,
    settings: Settings,
    config: RaterConfig,
    spec: RaterSpec,
    metrics: dict[str, float],
    training_rows: int,
    config_paths: list[Path],
    model: Any,
    tokenizer: Any,
) -> str:
    """Log everything about one trained rater and register its model. Returns the run id."""
    with mlflow.start_run(run_name=spec.model_name.rsplit(".", 1)[-1]) as run:
        mlflow.log_params(
            {
                "condition": config.condition,
                "rater_index": spec.index,
                "partition_id": spec.partition_id,
                "table": config.table,
                "subsample": config.subsample,
                "seed": config.seed,
                "base_model": config.base_model.repo_id,
                "base_model_revision": config.base_model.revision,
                **{
                    f"training.{name}": value
                    for name, value in config.training.model_dump().items()
                },
            }
        )
        for path in config_paths:
            mlflow.log_artifact(str(path))
        for dataset in _input_datasets(settings, config):
            log_table_input(spark, settings, dataset)
        mlflow.log_metrics({f"validation.{name}": value for name, value in metrics.items()})
        mlflow.log_metric("rows.training", training_rows)
        mlflow.transformers.log_model(
            transformers_model={"model": model, "tokenizer": tokenizer},
            name="model",
            task="text-classification",
            registered_model_name=spec.model_name,
        )
    require_git_commit(run.info.run_id)
    return run.info.run_id
