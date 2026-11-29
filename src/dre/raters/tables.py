"""Spark edge: read the per-comment rows that selection and validation work on."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from pyspark.sql import functions as F

from dre.data import COMMENT_PARTITIONS, JIGSAW_VALIDATION, SOURCE_JIGSAW
from dre.raters.config import RaterConfig
from dre.settings import Settings

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession


def _comment_rows(spark: SparkSession, settings: Settings, table: str) -> DataFrame:
    """One row per comment of a curated table, which holds one row per annotation."""
    return (
        spark.table(settings.table_fqn(settings.schemas.curated, table))
        .select("id", "text_key", "split", "toxicity_mean")
        .distinct()
    )


def collect_comment_keys(
    spark: SparkSession, settings: Settings, config: RaterConfig
) -> pd.DataFrame:
    """Per-comment keys and labels, without text, for the config's table and partition scheme."""
    comments = _comment_rows(spark, settings, config.table)
    if config.partitions is not None:
        partitions = spark.table(
            settings.table_fqn(settings.schemas.curated, COMMENT_PARTITIONS)
        ).filter((F.col("source") == SOURCE_JIGSAW) & (F.col("scheme") == config.partitions.scheme))
        comments = comments.join(partitions.select("id", "partition_id"), "id", "left")
    return comments.toPandas()


def collect_texts(
    spark: SparkSession, settings: Settings, table: str, comment_ids: list[int]
) -> pd.Series:
    """Comment text by id, for the given ids only."""
    wanted = spark.createDataFrame([(comment_id,) for comment_id in comment_ids], "id long")
    texts = (
        spark.table(settings.table_fqn(settings.schemas.curated, table))
        .select("id", "comment_text")
        .distinct()
        .join(wanted, "id")
        .toPandas()
    )
    return texts.set_index("id")["comment_text"]


def collect_validation(spark: SparkSession, settings: Settings) -> pd.DataFrame:
    """The validation comments with their text and soft toxicity label, one row per comment."""
    return (
        spark.table(settings.table_fqn(settings.schemas.curated, JIGSAW_VALIDATION))
        .select("id", "comment_text", "toxicity_mean")
        .distinct()
        .toPandas()
    )
