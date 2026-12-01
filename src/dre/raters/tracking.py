"""MLflow edge: log one rater's config, inputs, metrics and model. Registering is a later choice."""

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

# Tags on every logged rater model. Promotion finds a condition's candidates and groups them into
# one training batch by these, so they are the contract between training and promotion.
RATER_TAG = "rater"
CONDITION_TAG = "condition"
BATCH_TAG = "training_batch"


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
    training_batch: str,
) -> tuple[str, str]:
    """Log everything about one trained rater and its tagged model, without registering it.

    ``training_batch`` ties together the raters one notebook run trained, so they can be promoted
    as a set. Returns the run id and the logged model's id.
    """
    with mlflow.start_run(run_name=spec.name) as run:
        mlflow.log_params(
            {
                "condition": config.condition,
                "training_batch": training_batch,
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
        model_info = mlflow.transformers.log_model(
            transformers_model={"model": model, "tokenizer": tokenizer},
            name="model",
            task="text-classification",
            tags={
                RATER_TAG: spec.name,
                CONDITION_TAG: config.condition,
                BATCH_TAG: training_batch,
            },
        )
    if model_info.model_id is None:
        raise RuntimeError(f"MLflow returned no model id for {spec.name}")
    require_git_commit(run.info.run_id)
    return run.info.run_id, model_info.model_id
