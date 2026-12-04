from pathlib import Path

import pytest
from pydantic import ValidationError

from dre.raters.config import (
    RaterConfig,
    ScoringConfig,
    load_evaluation_config,
    load_rater_config,
    load_scoring_config,
    report_groups,
)
from dre.settings import Settings

CONF = Path(__file__).parent.parent / "conf"

VALID = {
    "condition": "random",
    "base_model": {"repo_id": "microsoft/deberta-v3-small", "revision": "abc123"},
    "table": "jigsaw_train",
    "partitions": {"scheme": "random", "ids": [0, 1, 2]},
    "subsample": 100,
    "seed": 1,
    "training": {
        "epochs": 1,
        "learning_rate": 2e-5,
        "batch_size": 8,
        "max_length": 64,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
    },
}


def config(**changes) -> RaterConfig:
    return RaterConfig.model_validate({**VALID, **changes})


def test_shipped_configs_load():
    random = load_rater_config(CONF / "raters" / "random.yaml")
    heldout = load_rater_config(CONF / "raters" / "heldout.yaml")
    assert random.partitions is not None
    assert random.partitions.ids == [0, 1, 2, 3, 4]
    assert heldout.table == "jigsaw_heldout_annotators"
    assert heldout.partitions is None
    assert load_evaluation_config(CONF / "rater_evaluation.yaml").label_threshold == 0.5


def test_raters_are_named_by_condition_and_index():
    names = [spec.model_name for spec in config().raters(Settings())]
    assert names == [
        "diverse_raters.models.rater_random_0",
        "diverse_raters.models.rater_random_1",
        "diverse_raters.models.rater_random_2",
    ]
    assert [spec.partition_id for spec in config().raters(Settings())] == [0, 1, 2]
    assert [spec.name for spec in config().raters(Settings())] == [
        "rater_random_0",
        "rater_random_1",
        "rater_random_2",
    ]


def test_a_config_without_partitions_names_one_rater():
    single = config(condition="heldout", table="jigsaw_heldout_annotators", partitions=None)
    [spec] = single.raters(Settings())
    assert (spec.index, spec.partition_id) == (0, None)
    assert spec.model_name.endswith("rater_heldout_0")


@pytest.mark.parametrize(
    "changes",
    [
        {"table": "jigsaw_heldout_annotators"},
        {"partitions": {"scheme": "random", "ids": [0, 0]}},
        {"partitions": {"scheme": "random", "ids": [-1]}},
        {"partitions": {"scheme": "random", "ids": []}},
        {"partitions": {"scheme": "cluster", "ids": [0]}},
        {"condition": "Bad Name"},
        {"subsample": 0},
        {"table": "jigsaw_validation"},
    ],
)
def test_invalid_configs_are_rejected(changes):
    with pytest.raises(ValidationError):
        config(**changes)


def test_shipped_scoring_config_names_existing_rater_configs():
    scoring = load_scoring_config(CONF / "scoring.yaml")
    assert scoring.alias == "champion"
    for name in scoring.rater_configs:
        assert (CONF / "raters" / name).is_file()


@pytest.mark.parametrize(
    "changes",
    [
        {"rater_configs": []},
        {"rater_configs": ["random.yaml", "random.yaml"]},
        {"chunk_size": 0},
        {"alias": ""},
    ],
)
def test_invalid_scoring_configs_are_rejected(changes):
    valid = {"rater_configs": ["random.yaml"], "chunk_size": 10, "alias": "champion"}
    with pytest.raises(ValidationError):
        ScoringConfig.model_validate({**valid, **changes})


def test_report_groups_hold_each_conditions_raters_but_never_the_trusted_one():
    heldout = config(condition="heldout", table="jigsaw_heldout_annotators", partitions=None)
    groups = report_groups([config(), heldout], Settings())
    assert groups == {"random": ["rater_random_0", "rater_random_1", "rater_random_2"]}


def test_two_configs_of_one_condition_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        report_groups([config(), config()], Settings())
