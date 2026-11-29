"""Spark edge: choose each rater's training comments in Spark and collect only those rows."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import pandas as pd
from pyspark.sql import Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from dre.data import COMMENT_PARTITIONS, JIGSAW_VALIDATION, SOURCE_JIGSAW
from dre.data.splits import hash_unit
from dre.data.tables import map_udf
from dre.raters.config import RaterConfig
from dre.raters.selection import SINGLE_RATER_GROUP, TRAIN_SPLIT
from dre.settings import Settings

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession


def _train_comments(spark: SparkSession, settings: Settings, config: RaterConfig) -> DataFrame:
    """One row per train-split comment of the config's table, tagged with its rater group.

    The curated tables hold one row per annotation, so the columns are made distinct first. For
    a partition config only the selected partitions' comments remain, and a comment's group is its
    partition id; otherwise everything is one group.
    """
    comments = (
        spark.table(settings.table_fqn(settings.schemas.curated, config.table))
        .select("id", "text_key", "split", "comment_text", "toxicity_mean")
        .distinct()
        .filter(F.col("split") == TRAIN_SPLIT)
    )
    if config.partitions is None:
        return comments.withColumn("rater_group", F.lit(SINGLE_RATER_GROUP))
    partitions = (
        spark.table(settings.table_fqn(settings.schemas.curated, COMMENT_PARTITIONS))
        .filter(
            (F.col("source") == SOURCE_JIGSAW)
            & (F.col("scheme") == config.partitions.scheme)
            & F.col("partition_id").isin(config.partitions.ids)
        )
        .select("id", F.col("partition_id").alias("rater_group"))
    )
    return comments.join(partitions, "id")


def collect_training_comments(
    spark: SparkSession, settings: Settings, config: RaterConfig
) -> pd.DataFrame:
    """Every rater's training rows for a config, in one query, subsampled in Spark.

    Rows are ranked within each rater group by the seeded hash of ``text_key`` (``id`` breaks ties)
    and cut to ``subsample``, so only the selected rows, text included, reach the driver.
    """
    hash_of = map_udf(partial(hash_unit, salt=config.subsample_salt), DoubleType())
    ranked = _train_comments(spark, settings, config).withColumn(
        "selection_hash", hash_of("text_key")
    )
    if config.subsample is not None:
        by_hash = Window.partitionBy("rater_group").orderBy("selection_hash", "id")
        ranked = (
            ranked.withColumn("rank", F.row_number().over(by_hash))
            .filter(F.col("rank") <= config.subsample)
            .drop("rank")
        )
    return ranked.select(
        "id", "split", "rater_group", "selection_hash", "comment_text", "toxicity_mean"
    ).toPandas()


def collect_validation(spark: SparkSession, settings: Settings) -> pd.DataFrame:
    """The validation comments with their text and soft toxicity label, one row per comment."""
    return (
        spark.table(settings.table_fqn(settings.schemas.curated, JIGSAW_VALIDATION))
        .select("id", "comment_text", "toxicity_mean")
        .distinct()
        .toPandas()
    )
