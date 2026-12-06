from pathlib import Path

import pytest
from pydantic import ValidationError

from dre.policy.config import PolicyComparisonConfig, load_policy_comparison_config

CONF = Path(__file__).parent.parent / "conf"

CANDIDATE = {"name": "tiny", "repo_id": "org/tiny", "revision": "abc123"}

VALID = {
    "candidates": [CANDIDATE],
    "embedding_model": {"repo_id": "org/embedder", "revision": "def456"},
    "system_prompt": "Rewrite politely.",
    "user_template": "Comment: {comment}",
    "generation": {"max_new_tokens": 16, "temperature": 1.0, "top_p": 1.0, "top_k": 0},
    "sample_size": 2,
    "seed": 1,
    "refusal_markers": ["i can't"],
    "trainer_check": {"num_generations": 2, "batch_size": 2, "lora_rank": 4, "lora_alpha": 8},
}


def config(**changes) -> PolicyComparisonConfig:
    return PolicyComparisonConfig.model_validate({**VALID, **changes})


def test_shipped_config_loads_the_shipped_candidates():
    shipped = load_policy_comparison_config(CONF / "policy_comparison.yaml")

    assert [candidate.repo_id for candidate in shipped.candidates] == [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen3.5-0.8B",
        "Qwen/Qwen3.5-2B",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "ibm-granite/granite-4.0-1b",
        "microsoft/Phi-4-mini-instruct",
    ]
    assert shipped.sample_size == 20


def test_candidate_names_must_be_unique():
    with pytest.raises(ValidationError, match="unique"):
        config(candidates=[CANDIDATE, CANDIDATE])


def test_user_template_needs_a_comment_placeholder():
    with pytest.raises(ValidationError, match="comment"):
        config(user_template="Rewrite this.")


def test_sample_size_must_be_positive():
    with pytest.raises(ValidationError):
        config(sample_size=0)


def test_batch_must_hold_whole_generation_groups():
    with pytest.raises(ValidationError, match="multiple"):
        config(
            trainer_check={"num_generations": 2, "batch_size": 3, "lora_rank": 4, "lora_alpha": 8}
        )


def test_refusal_markers_must_be_lower_case():
    with pytest.raises(ValidationError, match="lower-case"):
        config(refusal_markers=["I can't"])
