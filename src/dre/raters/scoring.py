"""Score a table of texts with every rater, appending only what is not yet scored.

Orchestrates the Spark, MLflow and transformers edges, so it is not unit-tested. What to score and
what a row holds are decided by the pure ``scores`` module.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pandas as pd

from dre.raters.config import ResolvedRater
from dre.raters.registry import load_rater
from dre.raters.score_table import append_scores, ensure_scores_table, scored_text_ids
from dre.raters.scores import chunks, score_rows, texts_to_score
from dre.raters.training import predict_scores
from dre.settings import Settings

if TYPE_CHECKING:
    from pyspark.sql import SparkSession


def score_texts(
    spark: SparkSession,
    settings: Settings,
    texts: pd.DataFrame,
    raters: Sequence[ResolvedRater],
    chunk_size: int,
    scoring_run_id: str,
) -> dict[str, int]:
    """Append every rater's missing scores for the ``text`` column; return rows added per rater.

    Each chunk is written as it is scored, so a rerun after a failure resumes where it stopped.
    A rater with nothing left to score is not loaded.
    """
    ensure_scores_table(spark, settings)
    requested = texts_to_score(texts, cached_ids=set())["text_id"].tolist()
    appended: dict[str, int] = {}
    for rater in raters:
        remaining = texts_to_score(texts, scored_text_ids(spark, settings, rater, requested))
        appended[rater.name] = len(remaining)
        if remaining.empty:
            continue
        model, tokenizer = load_rater(rater)
        for chunk in chunks(remaining, chunk_size):
            scores = predict_scores(model, tokenizer, chunk["text"].tolist(), rater.max_length)
            rows = score_rows(
                chunk["text_id"].tolist(), scores, rater, datetime.now(UTC), scoring_run_id
            )
            append_scores(spark, settings, rows)
    return appended
