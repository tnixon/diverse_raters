"""Transformers edge: fine-tune an encoder on soft toxicity labels and score texts with it.

Needs the ``train`` extra and weights on disk, so it is not unit-tested. It knows nothing of Spark:
texts and labels arrive as plain sequences.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dre.data.download import ensure_file
from dre.raters.config import BaseModelConfig, TrainingSettings
from dre.settings import Settings

SCORING_BATCH_SIZE = 64


def base_model_path(settings: Settings, base_model: BaseModelConfig) -> Path:
    return Path(settings.volume_path) / "models" / base_model.repo_id / base_model.revision


def ensure_base_model(settings: Settings, base_model: BaseModelConfig) -> Path:
    """Download the pinned base model into the volume once; later runs reuse it.

    There is no reload: delete the folder by hand to fetch it again.
    """
    destination = base_model_path(settings, base_model)

    def fetch(staging: Path) -> None:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=base_model.repo_id,
            revision=base_model.revision,
            local_dir=str(staging / destination.name),
        )

    ensure_file(destination, fetch, reload=False)
    return destination


def train_rater(
    texts: Sequence[str],
    labels: Sequence[float],
    base_model_directory: Path,
    training: TrainingSettings,
    seed: int,
    output_directory: Path,
) -> tuple[Any, Any]:
    """Fine-tune the encoder with one sigmoid output on the soft labels; return model, tokenizer."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model_directory)
    # One logit with this problem type trains with binary cross-entropy on float labels.
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_directory, num_labels=1, problem_type="multi_label_classification"
    )
    encodings = tokenizer(list(texts), truncation=True, max_length=training.max_length)

    class SoftLabelDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(labels)

        def __getitem__(self, position: int) -> dict[str, Any]:
            item = {name: values[position] for name, values in encodings.items()}
            item["labels"] = [float(labels[position])]
            return item

    arguments = TrainingArguments(
        output_dir=str(output_directory),
        num_train_epochs=training.epochs,
        learning_rate=training.learning_rate,
        per_device_train_batch_size=training.batch_size,
        weight_decay=training.weight_decay,
        warmup_ratio=training.warmup_ratio,
        seed=seed,
        save_strategy="no",
        report_to=[],
    )
    Trainer(
        model=model,
        args=arguments,
        train_dataset=SoftLabelDataset(),
        data_collator=_pad_collator(tokenizer),
    ).train()
    return model, tokenizer


def _pad_collator(tokenizer: Any) -> Any:
    import torch

    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        labels = torch.tensor([item.pop("labels") for item in items], dtype=torch.float)
        batch = tokenizer.pad(items, return_tensors="pt")
        batch["labels"] = labels
        return batch

    return collate


def predict_scores(model: Any, tokenizer: Any, texts: Sequence[str], max_length: int) -> np.ndarray:
    """Toxicity score in [0, 1] for each text: the sigmoid of the single logit."""
    import torch

    model.eval()
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), SCORING_BATCH_SIZE):
            batch = tokenizer(
                list(texts[start : start + SCORING_BATCH_SIZE]),
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(model.device)
            logits = model(**batch).logits.squeeze(-1)
            scores.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(scores)
