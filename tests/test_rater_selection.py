import pandas as pd
import pytest

from dre.raters.selection import SINGLE_RATER_GROUP, rater_training_rows


def collected(count: int = 60, groups: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": range(count),
            "split": ["train"] * count,
            "rater_group": [i % groups for i in range(count)],
            "selection_hash": [((i * 37) % count) / count for i in range(count)],
            "comment_text": [f"text {i}" for i in range(count)],
            "toxicity_mean": [0.0] * count,
        }
    )


def test_only_the_requested_group_is_returned():
    rows = rater_training_rows(collected(), 1, None)
    assert set(rows["rater_group"]) == {1}
    assert len(rows) == 20


def test_rows_are_in_hash_order_whatever_the_input_order():
    frame = collected()
    shuffled = frame.sample(frac=1, random_state=7)
    first = rater_training_rows(frame, 0, None)
    again = rater_training_rows(shuffled, 0, None)
    assert list(first["id"]) == list(again["id"])
    assert list(first["selection_hash"]) == sorted(first["selection_hash"])


def test_equal_hashes_are_ordered_by_id():
    frame = collected().assign(selection_hash=0.5)
    rows = rater_training_rows(frame.iloc[::-1], 0, None)
    assert list(rows["id"]) == sorted(rows["id"])


def test_unpartitioned_rater_uses_the_single_group():
    frame = collected().assign(rater_group=SINGLE_RATER_GROUP)
    assert len(rater_training_rows(frame, None, 60)) == 60


def test_non_train_rows_fail_even_if_spark_let_them_through():
    frame = collected()
    frame.loc[0, "split"] = "validation"
    with pytest.raises(ValueError, match="outside the train split"):
        rater_training_rows(frame, 0, None)


def test_fewer_rows_than_the_subsample_fail():
    with pytest.raises(ValueError, match="fewer than"):
        rater_training_rows(collected(), 0, 21)


def test_a_group_with_no_rows_fails():
    with pytest.raises(ValueError, match="no training comments"):
        rater_training_rows(collected(), 9, None)


def test_missing_columns_fail():
    with pytest.raises(ValueError, match="missing columns"):
        rater_training_rows(collected().drop(columns="selection_hash"), 0, None)
