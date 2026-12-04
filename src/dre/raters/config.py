"""Typed configuration for rater training, loaded from ``conf/raters/*.yaml``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dre.data import JIGSAW_HELDOUT_ANNOTATORS, JIGSAW_TRAIN
from dre.settings import Settings


class BaseModelConfig(BaseModel):
    """A pretrained encoder, pinned to a revision so reruns start from the same weights."""

    model_config = ConfigDict(frozen=True)

    repo_id: str
    revision: str


class PartitionSelection(BaseModel):
    """Which partitions of ``curated.comment_partitions`` get a rater each."""

    model_config = ConfigDict(frozen=True)

    scheme: Literal["random"]
    ids: list[int] = Field(min_length=1)

    @field_validator("ids")
    @classmethod
    def _ids_are_unique_and_non_negative(cls, ids: list[int]) -> list[int]:
        if len(set(ids)) != len(ids) or any(partition_id < 0 for partition_id in ids):
            raise ValueError(f"partition ids must be unique and non-negative, got {ids}")
        return ids


class TrainingSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    batch_size: int = Field(gt=0)
    max_length: int = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_ratio: float = Field(ge=0, lt=1)


class RaterSpec(BaseModel):
    """One rater to train: its position in the condition and the partition it sees, if any."""

    model_config = ConfigDict(frozen=True)

    index: int
    partition_id: int | None
    name: str
    model_name: str


class RaterConfig(BaseModel):
    """Everything that distinguishes one condition's raters from another's."""

    model_config = ConfigDict(frozen=True)

    condition: str = Field(pattern=r"^[a-z0-9_]+$")
    base_model: BaseModelConfig
    table: Literal["jigsaw_train", "jigsaw_heldout_annotators"]
    partitions: PartitionSelection | None = None
    subsample: int | None = Field(default=None, gt=0)
    seed: int
    training: TrainingSettings

    @model_validator(mode="after")
    def _partitions_only_split_the_training_table(self) -> RaterConfig:
        if self.partitions is not None and self.table != JIGSAW_TRAIN:
            raise ValueError(f"partitions are only defined for {JIGSAW_TRAIN}, not {self.table}")
        return self

    @property
    def subsample_salt(self) -> str:
        return f"{self.seed}:subsample"

    def raters(self, settings: Settings) -> list[RaterSpec]:
        partition_ids: list[int | None] = list(self.partitions.ids) if self.partitions else [None]
        names = [f"rater_{self.condition}_{index}" for index in range(len(partition_ids))]
        return [
            RaterSpec(
                index=index,
                partition_id=partition_id,
                name=names[index],
                model_name=settings.model_name(names[index]),
            )
            for index, partition_id in enumerate(partition_ids)
        ]


class ResolvedRater(BaseModel):
    """The exact registered model version that scores for a rater."""

    model_config = ConfigDict(frozen=True)

    name: str
    model_name: str
    model_version: int
    model_id: str
    max_length: int


def report_groups(configs: Sequence[RaterConfig], settings: Settings) -> dict[str, list[str]]:
    """Rater names averaged together in the report, by condition.

    Raters trained on held-out annotators are trusted scorers, so they are in no group and never
    enter a mean with the raters a policy is trained against.
    """
    conditions = [config.condition for config in configs]
    if len(set(conditions)) != len(conditions):
        raise ValueError(f"conditions must be unique, got {conditions}")
    return {
        config.condition: [spec.name for spec in config.raters(settings)]
        for config in configs
        if config.table != JIGSAW_HELDOUT_ANNOTATORS
    }


class EvaluationConfig(BaseModel):
    """Thresholds shared by every rater, so matched competence is measured one way."""

    model_config = ConfigDict(frozen=True)

    label_threshold: float = Field(gt=0, lt=1)
    clean_threshold: float = Field(gt=0, lt=1)


class ScoringConfig(BaseModel):
    """Which raters score a table of texts, and how many texts go to the cache at a time."""

    model_config = ConfigDict(frozen=True)

    rater_configs: list[str] = Field(min_length=1)
    chunk_size: int = Field(gt=0)
    alias: str = Field(min_length=1)

    @field_validator("rater_configs")
    @classmethod
    def _rater_configs_are_unique(cls, names: list[str]) -> list[str]:
        if len(set(names)) != len(names):
            raise ValueError(f"rater configs must be unique, got {names}")
        return names


def _load_yaml(path: str | Path) -> dict:
    with open(path) as handle:
        return yaml.safe_load(handle)


def load_rater_config(path: str | Path) -> RaterConfig:
    return RaterConfig.model_validate(_load_yaml(path))


def load_evaluation_config(path: str | Path) -> EvaluationConfig:
    return EvaluationConfig.model_validate(_load_yaml(path))


def load_scoring_config(path: str | Path) -> ScoringConfig:
    return ScoringConfig.model_validate(_load_yaml(path))
