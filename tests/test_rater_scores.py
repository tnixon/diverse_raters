import hashlib

import numpy as np
import pandas as pd
import pytest

from dre.raters.scores import SCORE_COLUMNS, score_rows, text_id, texts_to_score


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


def test_score_rows_are_long_with_the_model_recorded():
    rows = score_rows(["x", "y"], np.array([0.2, 0.9]), "rater_a", "m-1", model_version=3)
    assert list(rows.columns) == SCORE_COLUMNS
    assert rows["rater"].tolist() == ["rater_a", "rater_a"]
    assert rows["model_id"].tolist() == ["m-1", "m-1"]
    assert rows["model_version"].tolist() == [3, 3]
    assert rows["score"].tolist() == [0.2, 0.9]


def test_an_unregistered_model_has_a_null_version():
    rows = score_rows(["x"], np.array([0.5]), "rater_a", "m-1", model_version=None)
    assert rows["model_version"].isna().all()


@pytest.mark.parametrize(
    "scores", [np.array([0.5]), np.array([0.5, np.nan]), np.array([0.5, 1.1]), np.array([-0.1, 0])]
)
def test_bad_scores_fail_before_they_are_written(scores):
    with pytest.raises(ValueError):
        score_rows(["x", "y"], scores, "rater_a", "m-1", model_version=None)
