"""Transformers edge: sentence embeddings, for similarity between a rewrite and its source.

Needs the ``train`` extra and weights on disk, so it is not unit-tested.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

# The length all-MiniLM-L6-v2 was trained to embed.
_MAX_LENGTH = 256


def embed(texts: Sequence[str], directory: Path) -> np.ndarray:
    """Mean of each text's token vectors, one row per text."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = AutoModel.from_pretrained(directory).eval()
    batch = tokenizer(
        list(texts), padding=True, truncation=True, max_length=_MAX_LENGTH, return_tensors="pt"
    )
    with torch.no_grad():
        token_vectors = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1)
    return ((token_vectors * mask).sum(dim=1) / mask.sum(dim=1)).numpy()
