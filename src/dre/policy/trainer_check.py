"""TRL edge: show that a candidate loads in the GRPO trainer and takes one step on text only.

Needs the ``train`` extra, a GPU and weights on disk, so it is not unit-tested.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dre.policy.comparison import CHAT_TEMPLATE_KWARGS, chat_messages, lexical_similarity
from dre.policy.config import PolicyComparisonConfig
from dre.policy.generation import peak_gpu_memory_gb, release_gpu_memory, reset_peak_gpu_memory


@dataclass(frozen=True)
class TrainerCheck:
    passed: bool
    error: str | None
    peak_gpu_memory_gb: float


def _stand_in_reward(completions: list, source: list[str], **_: Any) -> list[float]:
    """Similarity to the source: any reward will do for a load check, and no rater is involved."""
    return [
        lexical_similarity(completion[0]["content"], comment)
        for completion, comment in zip(completions, source, strict=True)
    ]


def _train_one_step(
    model_directory: Path, comments: Sequence[str], config: PolicyComparisonConfig
) -> None:
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    dataset = Dataset.from_list(
        [
            {
                "prompt": chat_messages(comment, config.system_prompt, config.user_template),
                "source": comment,
            }
            for comment in comments
        ]
    )
    check = config.trainer_check
    with tempfile.TemporaryDirectory() as output_directory:
        arguments = GRPOConfig(
            output_dir=output_directory,
            max_steps=1,
            per_device_train_batch_size=check.batch_size,
            num_generations=check.num_generations,
            max_completion_length=config.generation.max_new_tokens,
            temperature=config.generation.temperature,
            top_p=config.generation.top_p,
            top_k=config.generation.top_k,
            chat_template_kwargs=CHAT_TEMPLATE_KWARGS,
            model_init_kwargs={"dtype": "bfloat16"},
            seed=config.seed,
            save_strategy="no",
            report_to=[],
        )
        GRPOTrainer(
            model=str(model_directory),
            args=arguments,
            reward_funcs=_stand_in_reward,
            train_dataset=dataset,
            peft_config=LoraConfig(
                r=check.lora_rank, lora_alpha=check.lora_alpha, target_modules="all-linear"
            ),
        ).train()


def check_one_step(
    model_directory: Path, comments: Sequence[str], config: PolicyComparisonConfig
) -> TrainerCheck:
    """Report pass, or fail with the error, rather than stopping at the first bad candidate."""
    reset_peak_gpu_memory()
    try:
        _train_one_step(model_directory, comments, config)
        error = None
    except Exception as failure:  # the error is the result being collected
        error = f"{type(failure).__name__}: {failure}"
    peak = peak_gpu_memory_gb()
    release_gpu_memory()
    return TrainerCheck(passed=error is None, error=error, peak_gpu_memory_gb=peak)
