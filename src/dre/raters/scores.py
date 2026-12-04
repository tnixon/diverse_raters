"""Pure helpers for the long scores table: what to score, the rows to write and how to read them."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Iterator, Sequence
from datetime import datetime

import numpy as np
import pandas as pd

from dre.raters.config import ResolvedRater

SCORES_TABLE = "scores"
SCORE_COLUMNS = [
    "text_id",
    "rater",
    "model_name",
    "model_version",
    "model_id",
    "score",
    "scored_at",
    "scoring_run_id",
]
# A text is scored once per model version. Retried or concurrent runs can still append a key twice.
CACHE_KEY = ["text_id", "model_name", "model_version"]


def text_id(text: str) -> str:
    """SHA-256 of the exact text, so identical text is one cache entry wherever it came from."""
    return hashlib.sha256(text.encode()).hexdigest()


def texts_to_score(texts: pd.DataFrame, cached_ids: Collection[str]) -> pd.DataFrame:
    """Distinct texts not yet scored, as ``text_id`` and ``text``, in a fixed order."""
    if "text" not in texts.columns:
        raise ValueError("texts must have a 'text' column")
    if texts["text"].isna().any():
        raise ValueError("texts must not contain nulls")
    distinct = pd.DataFrame({"text": texts["text"].drop_duplicates()})
    distinct["text_id"] = distinct["text"].map(text_id)
    remaining = distinct[~distinct["text_id"].isin(set(cached_ids))]
    return remaining.sort_values("text_id").reset_index(drop=True)[["text_id", "text"]]


def chunks(frame: pd.DataFrame, size: int) -> Iterator[pd.DataFrame]:
    """Consecutive slices of at most ``size`` rows."""
    for start in range(0, len(frame), size):
        yield frame.iloc[start : start + size]


def score_rows(
    text_ids: Sequence[str],
    scores: np.ndarray,
    rater: ResolvedRater,
    scored_at: datetime,
    scoring_run_id: str,
) -> pd.DataFrame:
    """One model's scores as rows of the long table, checked before they can be written."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) != len(text_ids):
        raise ValueError(f"{len(text_ids)} text ids but scores of shape {scores.shape}")
    if np.isnan(scores).any():
        raise ValueError(f"{rater.name} produced NaN scores")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError(f"{rater.name} produced scores outside [0, 1]")
    if scored_at.tzinfo is None:
        raise ValueError(f"scored_at needs a timezone, got {scored_at}")
    return pd.DataFrame(
        {
            "text_id": list(text_ids),
            "rater": rater.name,
            "model_name": rater.model_name,
            "model_version": rater.model_version,
            "model_id": rater.model_id,
            "score": scores,
            "scored_at": scored_at,
            "scoring_run_id": scoring_run_id,
        }
    )[SCORE_COLUMNS]


def wide_scores(
    long: pd.DataFrame, text_ids: Sequence[str], raters: Sequence[ResolvedRater]
) -> pd.DataFrame:
    """One row per requested text id, in order, and one column per rater.

    Only rows of each rater's own model version count, and a key written more than once
    takes its latest row. Raises unless every text has a score from every rater.
    """
    latest = long.sort_values("scored_at", kind="stable").drop_duplicates(CACHE_KEY, keep="last")
    columns: dict[str, np.ndarray] = {}
    for rater in raters:
        own = latest[
            (latest["model_name"] == rater.model_name)
            & (latest["model_version"] == rater.model_version)
        ]
        column = own.set_index("text_id")["score"].reindex(list(text_ids))
        if column.isna().any():
            raise ValueError(f"{column.isna().sum()} texts have no score from {rater.name}")
        columns[rater.name] = column.to_numpy()
    return pd.DataFrame(columns, index=list(text_ids))
