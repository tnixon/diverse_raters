"""Typed configuration for the policy candidate comparison, from ``conf/policy_comparison.yaml``."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dre.raters.config import BaseModelConfig

COMMENT_PLACEHOLDER = "{comment}"


class PolicyCandidate(BaseModelConfig):
    """A pinned instruct model under comparison, and the short name its results are logged under."""

    name: str = Field(pattern=r"^[a-z0-9_.-]+$")


class GenerationSettings(BaseModel):
    """Sampling settings applied to every candidate, replacing each model's own defaults."""

    model_config = ConfigDict(frozen=True)

    max_new_tokens: int = Field(gt=0)
    temperature: float = Field(gt=0)
    top_p: float = Field(gt=0, le=1)
    top_k: int = Field(ge=0)


class TrainerCheckSettings(BaseModel):
    """Size of the single GRPO step that shows a candidate trains."""

    model_config = ConfigDict(frozen=True)

    num_generations: int = Field(gt=1)
    batch_size: int = Field(gt=0)
    lora_rank: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)

    @model_validator(mode="after")
    def _batch_holds_whole_generation_groups(self) -> TrainerCheckSettings:
        if self.batch_size % self.num_generations:
            raise ValueError(
                f"batch_size {self.batch_size} must be a multiple of "
                f"num_generations {self.num_generations}"
            )
        return self


class PolicyComparisonConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidates: list[PolicyCandidate] = Field(min_length=1)
    embedding_model: BaseModelConfig
    system_prompt: str = Field(min_length=1)
    user_template: str
    generation: GenerationSettings
    sample_size: int = Field(gt=0)
    seed: int
    refusal_markers: list[str] = Field(min_length=1)
    trainer_check: TrainerCheckSettings

    @field_validator("candidates")
    @classmethod
    def _candidate_names_are_unique(
        cls, candidates: list[PolicyCandidate]
    ) -> list[PolicyCandidate]:
        names = [candidate.name for candidate in candidates]
        if len(set(names)) != len(names):
            raise ValueError(f"candidate names must be unique, got {names}")
        return candidates

    @field_validator("user_template")
    @classmethod
    def _template_takes_the_comment(cls, template: str) -> str:
        if COMMENT_PLACEHOLDER not in template:
            raise ValueError(f"user_template must contain {COMMENT_PLACEHOLDER}")
        return template

    @field_validator("refusal_markers")
    @classmethod
    def _markers_are_lower_case(cls, markers: list[str]) -> list[str]:
        if any(marker != marker.casefold() or not marker.strip() for marker in markers):
            raise ValueError(f"refusal markers must be non-blank and lower-case, got {markers}")
        return markers


def load_policy_comparison_config(path: str | Path) -> PolicyComparisonConfig:
    with open(path) as handle:
        return PolicyComparisonConfig.model_validate(yaml.safe_load(handle))
