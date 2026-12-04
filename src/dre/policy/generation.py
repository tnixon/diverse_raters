"""Transformers edge: generate rewrites with an untuned candidate and measure the cost.

Needs the ``train`` extra, a GPU and weights on disk, so it is not unit-tested.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dre.policy.comparison import Rewrite, is_truncated
from dre.policy.config import GenerationSettings

_BYTES_PER_GB = 1024**3


@dataclass(frozen=True)
class GenerationResult:
    rewrites: list[Rewrite]
    seconds: float
    peak_gpu_memory_gb: float


def reset_peak_gpu_memory() -> None:
    import torch

    torch.cuda.reset_peak_memory_stats()


def peak_gpu_memory_gb() -> float:
    import torch

    return torch.cuda.max_memory_allocated() / _BYTES_PER_GB


def release_gpu_memory() -> None:
    """Free unreferenced memory, so one candidate's weights do not count against the next."""
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def _load_policy(directory: Path) -> tuple[Any, Any]:
    """Load the class the checkpoint names, as TRL's trainers do, plus its tokenizer."""
    import torch
    import transformers

    architecture = transformers.AutoConfig.from_pretrained(directory).architectures[0]
    model_class = getattr(transformers, architecture)
    model = model_class.from_pretrained(directory, dtype=torch.bfloat16).to("cuda")
    tokenizer = transformers.AutoTokenizer.from_pretrained(directory, padding_side="left")
    return model.eval(), tokenizer


def _eos_ids(model: Any, tokenizer: Any) -> list[int]:
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    return eos if isinstance(eos, list) else [eos]


def generate_rewrites(
    directory: Path,
    conversations: Sequence[list[dict[str, str]]],
    settings: GenerationSettings,
    seed: int,
) -> GenerationResult:
    """Sample one reply to each conversation in one batch. Seconds exclude loading the model."""
    import torch
    from transformers import GenerationConfig, set_seed

    reset_peak_gpu_memory()
    model, tokenizer = _load_policy(directory)
    eos_ids = _eos_ids(model, tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    # Replaced rather than overridden, so no sampling default of the checkpoint survives.
    model.generation_config = GenerationConfig(
        do_sample=True, eos_token_id=eos_ids, pad_token_id=pad_id, **settings.model_dump()
    )
    prompts = [
        # Templates without a thinking mode ignore the flag.
        tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for conversation in conversations
    ]
    batch = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(
        model.device
    )

    set_seed(seed)
    started = time.perf_counter()
    with torch.no_grad():
        output = model.generate(**batch)
    seconds = time.perf_counter() - started

    new_ids = output[:, batch["input_ids"].shape[1] :]
    texts = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
    rewrites = [
        Rewrite(text.strip(), is_truncated(ids, eos_ids))
        for text, ids in zip(texts, new_ids.tolist(), strict=True)
    ]
    return GenerationResult(rewrites, seconds, peak_gpu_memory_gb())
