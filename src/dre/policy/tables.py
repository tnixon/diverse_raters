"""Spark edge: read the source comments the candidates rewrite."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from dre.data import JIGSAW_SEARCH_SOURCES
from dre.settings import Settings

if TYPE_CHECKING:
    from pyspark.sql import SparkSession


def collect_search_sources(spark: SparkSession, settings: Settings, version: int) -> pd.DataFrame:
    """The source comments at one Delta version, so the version logged is the version read."""
    table_name = settings.table_fqn(settings.schemas.curated, JIGSAW_SEARCH_SOURCES)
    return (
        spark.read.option("versionAsOf", version)
        .table(table_name)
        .select("id", "text_key", "comment_text")
        .distinct()
        .toPandas()
    )
