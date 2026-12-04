"""Spark edge for ``results.scores``, an append-only inference table.

Rows are only ever added: the table refuses updates and deletes, so there is no reload.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce
from operator import or_
from typing import TYPE_CHECKING

import pandas as pd
from pyspark.sql import functions as F

from dre.raters.config import ResolvedRater
from dre.raters.scores import SCORE_COLUMNS, SCORES_TABLE
from dre.settings import Settings

if TYPE_CHECKING:
    from pyspark.sql import Column, DataFrame, SparkSession

SCHEMA = (
    "text_id STRING, rater STRING, model_name STRING, model_version INT, model_id STRING, "
    "score DOUBLE, scored_at TIMESTAMP, scoring_run_id STRING"
)
TABLE_PROPERTIES = "'delta.appendOnly' = 'true', 'delta.enableChangeDataFeed' = 'true'"


def _table_name(settings: Settings) -> str:
    return settings.table_fqn(settings.schemas.results, SCORES_TABLE)


def _scored_by(rater: ResolvedRater) -> Column:
    return F.col("model_id") == rater.model_id


def _rows_for_texts(spark: SparkSession, settings: Settings, text_ids: Sequence[str]) -> DataFrame:
    # A join, not an ``isin`` list: a table of texts can be far too long for literals.
    wanted = spark.createDataFrame(pd.DataFrame({"text_id": sorted(set(text_ids))}))
    return spark.table(_table_name(settings)).join(wanted, "text_id", "left_semi")


def ensure_scores_table(spark: SparkSession, settings: Settings) -> None:
    spark.sql(
        f"CREATE TABLE IF NOT EXISTS {_table_name(settings)} ({SCHEMA}) "
        f"TBLPROPERTIES ({TABLE_PROPERTIES})"
    )


def scored_text_ids(
    spark: SparkSession, settings: Settings, rater: ResolvedRater, text_ids: Sequence[str]
) -> set[str]:
    """Which of these texts the rater's model has already scored."""
    scored = _rows_for_texts(spark, settings, text_ids).filter(_scored_by(rater))
    return set(scored.select("text_id").distinct().toPandas()["text_id"])


def append_scores(spark: SparkSession, settings: Settings, rows: pd.DataFrame) -> None:
    if list(rows.columns) != SCORE_COLUMNS:
        raise ValueError(f"score rows need columns {SCORE_COLUMNS}, got {list(rows.columns)}")
    spark.createDataFrame(rows, schema=SCHEMA).write.mode("append").saveAsTable(
        _table_name(settings)
    )


def read_scores(
    spark: SparkSession,
    settings: Settings,
    raters: Sequence[ResolvedRater],
    text_ids: Sequence[str],
) -> pd.DataFrame:
    """Every row these raters' models wrote for these texts."""
    return (
        _rows_for_texts(spark, settings, text_ids)
        .filter(reduce(or_, (_scored_by(rater) for rater in raters)))
        .toPandas()
    )
