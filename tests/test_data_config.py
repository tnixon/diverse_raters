from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from dre.data.config import DataConfig, PartitionConfig, load_data_config, load_partition_config

SHIPPED_CONFIG = Path(__file__).parent.parent / "conf" / "data.yaml"
SHIPPED_PARTITIONS = Path(__file__).parent.parent / "conf" / "partitions.yaml"


def shipped_values() -> dict:
    return yaml.safe_load(SHIPPED_CONFIG.read_text())


def test_shipped_config_loads():
    config = load_data_config(SHIPPED_CONFIG)
    assert sum(config.comment_splits.values()) == pytest.approx(1.0)
    assert config.comment_salt != config.annotator_salt


@pytest.mark.parametrize(
    "fractions",
    [{"train": 0.5, "validation": 0.1}, {"train": 1.0}, {"train": 1.2, "validation": -0.2}, {}],
)
def test_bad_split_fractions_are_rejected(fractions):
    with pytest.raises(ValidationError):
        DataConfig.model_validate({**shipped_values(), "comment_splits": fractions})


def test_shipped_config_sets_the_heldout_rule():
    config = load_data_config(SHIPPED_CONFIG)
    assert config.require_heldout_rule() == (0.1, 500_000)


def test_heldout_rule_fails_fast_when_unset():
    values = {
        **shipped_values(),
        "heldout_annotator_fraction": None,
        "min_heldout_annotations": None,
    }
    with pytest.raises(ValueError, match="data_profile"):
        DataConfig.model_validate(values).require_heldout_rule()


def test_heldout_rule_is_returned_once_set():
    values = {
        **shipped_values(),
        "heldout_annotator_fraction": 0.1,
        "min_heldout_annotations": 5000,
    }
    assert DataConfig.model_validate(values).require_heldout_rule() == (0.1, 5000)


def test_search_source_fields_are_validated():
    values = shipped_values()
    values["search_sources"] = {**values["search_sources"], "count": 0}
    with pytest.raises(ValidationError):
        DataConfig.model_validate(values)


def test_salts_are_distinct_per_purpose():
    config = load_data_config(SHIPPED_CONFIG)
    assert len({config.comment_salt, config.annotator_salt, config.search_sources_salt}) == 3


@pytest.mark.parametrize("fraction", [0, 1, -0.1])
def test_bad_heldout_fraction_is_rejected(fraction):
    with pytest.raises(ValidationError):
        DataConfig.model_validate({**shipped_values(), "heldout_annotator_fraction": fraction})


def test_missing_field_is_rejected():
    values = shipped_values()
    del values["kaggle"]
    with pytest.raises(ValidationError):
        DataConfig.model_validate(values)


def test_shipped_partition_config_is_five_random_partitions():
    config = load_partition_config(SHIPPED_PARTITIONS)
    assert (config.scheme, config.k) == ("random", 5)


@pytest.mark.parametrize("override", [{"scheme": "cluster"}, {"k": 1}, {"k": 0}])
def test_bad_partition_config_is_rejected(override):
    values = {**yaml.safe_load(SHIPPED_PARTITIONS.read_text()), **override}
    with pytest.raises(ValidationError):
        PartitionConfig.model_validate(values)


def test_partition_salt_is_distinct_from_the_data_salts():
    data = load_data_config(SHIPPED_CONFIG)
    partitions = load_partition_config(SHIPPED_PARTITIONS)
    data_salts = {data.comment_salt, data.annotator_salt, data.search_sources_salt}
    assert partitions.salt not in data_salts
