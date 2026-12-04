import hashlib
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from dre.raters.config import ResolvedRater
from dre.raters.scores import (
    SCORE_COLUMNS,
    chunks,
    score_rows,
    text_id,
    texts_to_score,
    wide_scores,
)

SCORED_AT = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)


def rater(name: str, version: int = 1, logged: str = "first") -> ResolvedRater:
    return ResolvedRater(
        name=name,
        model_name=f"catalog.models.{name}",
        model_version=version,
        model_id=f"m-{name}-{logged}",
        max_length=64,
    )


def rows(
    texts: list[str],
    scores: list[float],
    of: ResolvedRater,
    scored_at: datetime = SCORED_AT,
) -> pd.DataFrame:
    return score_rows(texts, np.array(scores), of, scored_at, "run-1")


def test_text_id_is_the_sha256_of_the_exact_text():
    assert text_id("Hello") == hashlib.sha256(b"Hello").hexdigest()
    assert text_id("Hello") != text_id("hello")
    assert text_id("Hello") != text_id("Hello ")


def test_texts_to_score_drops_duplicates_and_cached_texts_in_a_fixed_order():
    texts = pd.DataFrame({"text": ["b", "a", "b", "c"]})
    first = texts_to_score(texts, cached_ids=set())
    assert sorted(first["text"]) == ["a", "b", "c"]
    assert first["text_id"].is_monotonic_increasing
    assert texts_to_score(texts.iloc[::-1], cached_ids=set()).equals(first)

    remaining = texts_to_score(texts, cached_ids={text_id("a")})
    assert sorted(remaining["text"]) == ["b", "c"]
    assert texts_to_score(texts, cached_ids={text_id(t) for t in "abc"}).empty


@pytest.mark.parametrize(
    "texts", [pd.DataFrame({"other": ["a"]}), pd.DataFrame({"text": ["a", None]})]
)
def test_unusable_texts_fail_fast(texts):
    with pytest.raises(ValueError):
        texts_to_score(texts, cached_ids=set())


def test_score_rows_record_the_model_the_time_and_the_run():
    result = rows(["x", "y"], [0.2, 0.9], rater("a", version=3))
    assert list(result.columns) == SCORE_COLUMNS
    assert result["rater"].tolist() == ["a", "a"]
    assert result["model_name"].tolist() == ["catalog.models.a"] * 2
    assert result["model_version"].tolist() == [3, 3]
    assert result["model_id"].tolist() == ["m-a-first"] * 2
    assert result["score"].tolist() == [0.2, 0.9]
    assert result["scored_at"].tolist() == [SCORED_AT, SCORED_AT]
    assert result["scoring_run_id"].tolist() == ["run-1", "run-1"]


@pytest.mark.parametrize("scores", [[0.5], [0.5, np.nan], [0.5, 1.1], [-0.1, 0.0]])
def test_bad_scores_fail_before_they_are_written(scores):
    with pytest.raises(ValueError):
        rows(["x", "y"], scores, rater("a"))


def test_a_score_time_without_a_timezone_is_rejected():
    with pytest.raises(ValueError, match="timezone"):
        rows(["x"], [0.5], rater("a"), scored_at=datetime(2026, 12, 3))


@pytest.mark.parametrize("size", [1, 2, 5, 9])
def test_chunks_cover_every_row_once_in_order(size):
    frame = pd.DataFrame({"n": range(5)})
    parts = list(chunks(frame, size))
    assert all(0 < len(part) <= size for part in parts)
    assert pd.concat(parts)["n"].tolist() == [0, 1, 2, 3, 4]


def test_an_empty_frame_has_no_chunks():
    assert list(chunks(pd.DataFrame({"n": []}), 3)) == []


def test_wide_scores_follow_the_requested_texts_and_raters():
    a, b = rater("a"), rater("b")
    long = pd.concat([rows(["x", "y"], [0.1, 0.2], a), rows(["y", "x"], [0.4, 0.3], b)])
    wide = wide_scores(long, ["y", "x", "y"], [b, a])
    assert list(wide.columns) == ["b", "a"]
    assert wide.index.tolist() == ["y", "x", "y"]
    assert wide["a"].tolist() == [0.2, 0.1, 0.2]
    assert wide["b"].tolist() == [0.4, 0.3, 0.4]


def test_wide_scores_take_the_latest_row_of_a_repeated_key():
    a = rater("a")
    later = rows(["x"], [0.8], a, scored_at=SCORED_AT + timedelta(hours=1))
    long = pd.concat([later, rows(["x"], [0.1], a)])
    assert wide_scores(long, ["x"], [a])["a"].tolist() == [0.8]


def test_wide_scores_count_only_the_raters_own_logged_model():
    other = rows(["x"], [0.9], rater("a", logged="other"), scored_at=SCORED_AT + timedelta(hours=1))
    long = pd.concat([rows(["x"], [0.1], rater("a")), other])
    assert wide_scores(long, ["x"], [rater("a")])["a"].tolist() == [0.1]


def test_scores_of_a_model_survive_its_promotion_to_a_new_version():
    long = rows(["x"], [0.1], rater("a", version=1))
    assert wide_scores(long, ["x"], [rater("a", version=2)])["a"].tolist() == [0.1]


@pytest.mark.parametrize("texts", [["x", "y"], ["z"]])
def test_every_text_must_be_scored_by_every_rater(texts):
    a, b = rater("a"), rater("b")
    long = pd.concat([rows(["x", "y"], [0.1, 0.2], a), rows(["x"], [0.3], b)])
    with pytest.raises(ValueError, match="no score"):
        wide_scores(long, texts, [a, b])
