"""Pure checks and ordering for the comments one rater trains on. No I/O, so it runs without Spark.

Spark picks the rows (``tables.collect_training_comments``); this module guards the result and
puts it in a deterministic order, so a seeded run sees the same batches every time.
"""

from __future__ import annotations

import pandas as pd

TRAIN_SPLIT = "train"
SINGLE_RATER_GROUP = 0
COLLECTED_COLUMNS = {
    "id",
    "split",
    "rater_group",
    "selection_hash",
    "comment_text",
    "toxicity_mean",
}


def rater_training_rows(
    collected: pd.DataFrame, partition_id: int | None, subsample: int | None
) -> pd.DataFrame:
    """One rater's training rows, in seeded hash order.

    ``collected`` holds the rows Spark chose for every rater of a config, labelled by
    ``rater_group``: the partition id, or ``SINGLE_RATER_GROUP`` when the rater has no partition.
    Only the train split is ever allowed, whatever table the rows came from, so a rater cannot see
    validation or search comments. Ordering by ``selection_hash`` then ``id`` makes the row
    sequence, and so the seeded Trainer's batches, identical on every run.
    """
    rater_group = SINGLE_RATER_GROUP if partition_id is None else partition_id
    missing = COLLECTED_COLUMNS - set(collected.columns)
    if missing:
        raise ValueError(f"collected rows are missing columns {sorted(missing)}")
    if (collected["split"] != TRAIN_SPLIT).any():
        raise ValueError(f"collected rows include comments outside the {TRAIN_SPLIT} split")

    rows = collected[collected["rater_group"] == rater_group]
    if rows.empty:
        raise ValueError(f"no training comments for rater group {rater_group}")
    if subsample is not None and len(rows) < subsample:
        raise ValueError(f"only {len(rows)} comments available, fewer than {subsample}")
    return rows.sort_values(["selection_hash", "id"]).reset_index(drop=True)
