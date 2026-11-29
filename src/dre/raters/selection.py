"""Pure selection of the comments one rater trains on. No I/O, so it runs without Spark."""

from __future__ import annotations

import pandas as pd

from dre.data.splits import hash_unit

TRAIN_SPLIT = "train"
COMMENT_COLUMNS = {"id", "text_key", "split", "toxicity_mean"}


def select_training_comments(
    comments: pd.DataFrame, partition_id: int | None, subsample: int | None, salt: str
) -> pd.DataFrame:
    """Choose one rater's training comments from one row per comment.

    ``comments`` has columns ``id, text_key, split, toxicity_mean`` and, when ``partition_id`` is
    set, ``partition_id`` (null for a comment with no partition). Only the train split is ever
    kept, whatever table the rows came from, so a rater cannot see validation or search comments.
    A subsample is the first rows in seeded hash order of the normalized-text key.
    """
    missing = COMMENT_COLUMNS - set(comments.columns)
    if missing:
        raise ValueError(f"comments is missing columns {sorted(missing)}")

    selected = comments[comments["split"] == TRAIN_SPLIT]
    if partition_id is not None:
        if "partition_id" not in comments.columns:
            raise ValueError("a partition rater needs a partition_id column")
        if selected["partition_id"].isna().any():
            raise ValueError("a train comment has no partition; rebuild the partitions")
        selected = selected[selected["partition_id"] == partition_id]
    if selected.empty:
        raise ValueError("no training comments left after filtering")

    if subsample is not None:
        if len(selected) < subsample:
            raise ValueError(f"only {len(selected)} comments available, fewer than {subsample}")
        order = selected["text_key"].map(lambda key: hash_unit(key, salt))
        selected = selected.assign(selection_hash=order).sort_values(["selection_hash", "id"])
        selected = selected.head(subsample).drop(columns="selection_hash")
    return selected.reset_index(drop=True)
