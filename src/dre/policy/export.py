"""Databricks edge: sample the source comments and hand them to the GPU machine as an MLflow run."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import mlflow

from dre.data import JIGSAW_SEARCH_SOURCES, RegisteredDataset
from dre.data.download import sha256_file
from dre.data.registration import delta_version, log_table_input
from dre.policy.comparison import sample_sources
from dre.policy.config import PolicyComparisonConfig
from dre.policy.tables import collect_search_sources
from dre.remote.handoff import log_frame
from dre.settings import Settings

if TYPE_CHECKING:
    from pyspark.sql import SparkSession

EXPORT_RUN_NAME = "policy_comparison_export"
SOURCES_ARTIFACT = "sources.parquet"
SOURCES_CONTEXT = "search_sources"
PARAM_SEED = "seed"
PARAM_SAMPLE_SIZE = "sample_size"
PARAM_CONFIG_SHA256 = "config_sha256"


def export_comparison_sample(
    spark: SparkSession, settings: Settings, config: PolicyComparisonConfig, config_path: Path
) -> str:
    """Log the sample the candidates will rewrite, with its lineage; return the export run id."""
    table_name = settings.table_fqn(settings.schemas.curated, JIGSAW_SEARCH_SOURCES)
    version = delta_version(spark, table_name)
    sample = sample_sources(
        collect_search_sources(spark, settings, version), config.sample_size, config.seed
    )
    with mlflow.start_run(run_name=EXPORT_RUN_NAME) as run:
        mlflow.log_params(
            {
                PARAM_SEED: config.seed,
                PARAM_SAMPLE_SIZE: config.sample_size,
                PARAM_CONFIG_SHA256: sha256_file(config_path),
            }
        )
        mlflow.log_artifact(str(config_path))
        log_table_input(
            spark,
            settings,
            RegisteredDataset(settings.schemas.curated, JIGSAW_SEARCH_SOURCES, SOURCES_CONTEXT, ""),
            version,
        )
        log_frame(sample, SOURCES_ARTIFACT)
    return str(run.info.run_id)
