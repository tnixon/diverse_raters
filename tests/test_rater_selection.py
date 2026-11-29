import pandas as pd
import pytest

from dre.raters.selection import select_training_comments

SALT = "1:subsample"


def comments(count: int = 300, partitions: int | None = None) -> pd.DataFrame:
    splits = ["train", "train", "validation", "search"]
    frame = pd.DataFrame(
        {
            "id": range(count),
            "text_key": [f"key{i}" for i in range(count)],
            "split": [splits[i % len(splits)] for i in range(count)],
            "toxicity_mean": [0.0] * count,
        }
    )
    if partitions is not None:
        frame["partition_id"] = [i % partitions for i in range(count)]
    return frame


def test_only_train_comments_are_ever_selected():
    selected = select_training_comments(comments(), None, None, SALT)
    assert set(selected["split"]) == {"train"}
    assert len(selected) == 150


def test_partition_filter_keeps_only_that_partition():
    selected = select_training_comments(comments(partitions=5), 3, None, SALT)
    assert set(selected["partition_id"]) == {3}
    assert not selected.empty


def test_train_comment_without_a_partition_fails():
    frame = comments(partitions=5).astype({"partition_id": "float"})
    frame.loc[0, "partition_id"] = None
    with pytest.raises(ValueError, match="no partition"):
        select_training_comments(frame, 1, None, SALT)


def test_unpartitioned_comments_are_fine_when_no_partition_is_asked_for():
    assert len(select_training_comments(comments(), None, None, SALT)) == 150


def test_subsample_has_exact_size_and_is_deterministic():
    first = select_training_comments(comments(), None, 40, SALT)
    again = select_training_comments(comments().sample(frac=1, random_state=0), None, 40, SALT)
    assert len(first) == 40
    assert list(first["id"]) == list(again["id"])


def test_subsample_depends_on_the_salt():
    first = select_training_comments(comments(), None, 40, "a")
    second = select_training_comments(comments(), None, 40, "b")
    assert set(first["id"]) != set(second["id"])


def test_subsample_larger_than_the_pool_fails():
    with pytest.raises(ValueError, match="fewer than"):
        select_training_comments(comments(), None, 151, SALT)


def test_missing_columns_fail():
    with pytest.raises(ValueError, match="missing columns"):
        select_training_comments(comments().drop(columns="toxicity_mean"), None, None, SALT)


def test_nothing_left_after_filtering_fails():
    frame = comments(partitions=5)
    with pytest.raises(ValueError, match="no training comments"):
        select_training_comments(frame, 9, None, SALT)
