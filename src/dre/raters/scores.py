"""Pure helpers for the long scores table: text ids, what is left to score, and the rows to write."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Sequence

import numpy as np
import pandas as pd

SCORE_COLUMNS = ["text_id", "rater", "model_id", "model_version", "score"]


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


def score_rows(
    text_ids: Sequence[str],
    scores: np.ndarray,
    rater: str,
    model_id: str,
    model_version: int | None,
) -> pd.DataFrame:
    """One model's scores as rows of the long table, checked before they can be written."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) != len(text_ids):
        raise ValueError(f"{len(text_ids)} text ids but scores of shape {scores.shape}")
    if np.isnan(scores).any():
        raise ValueError(f"{rater} produced NaN scores")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError(f"{rater} produced scores outside [0, 1]")
    return pd.DataFrame(
        {
            "text_id": list(text_ids),
            "rater": rater,
            "model_id": model_id,
            "model_version": pd.array([model_version] * len(scores), dtype="Int64"),
            "score": scores,
        }
    )[SCORE_COLUMNS]
