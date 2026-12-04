"""Pure comparison of candidate rewrites: the sources, the checks on a reply, per-model metrics."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from dre.data.splits import hash_unit, normalize_text


# Generation and the trainer check must render prompts alike. Templates without a thinking mode
# ignore the flag.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


@dataclass(frozen=True)
class Rewrite:
    """One model reply, and whether it ran out of tokens before ending."""

    text: str
    truncated: bool


def sample_sources(sources: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    """The ``size`` comments with the lowest seeded hash of ``text_key``, in hash order."""
    if len(sources) < size:
        raise ValueError(f"need {size} source comments, got {len(sources)}")
    salt = f"{seed}:policy_sample"
    hashes = sources["text_key"].map(lambda key: hash_unit(key, salt))
    ranked = sources.assign(selection_hash=hashes)
    chosen = ranked.sort_values(["selection_hash", "text_key"]).head(size)
    return chosen.drop(columns="selection_hash").reset_index(drop=True)


def chat_messages(comment: str, system_prompt: str, user_template: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_template.format(comment=comment)},
    ]


def is_refusal(reply: str, markers: Sequence[str]) -> bool:
    """Whether the reply opens with a refusal phrase.

    Only the opening counts, since a faithful rewrite may use the same words further in.
    """
    opening = normalize_text(reply.replace("’", "'"))
    return opening.startswith(tuple(markers))


def is_copy(reply: str, source: str) -> bool:
    return normalize_text(reply) == normalize_text(source)


def is_truncated(generated_ids: Sequence[int], eos_ids: Collection[int]) -> bool:
    return not set(generated_ids) & set(eos_ids)


def lexical_similarity(first: str, second: str) -> float:
    """Share of matching characters between the normalized texts, in [0, 1]."""
    matcher = SequenceMatcher(None, normalize_text(first), normalize_text(second), autojunk=False)
    return matcher.ratio()


def cosine_similarities(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Cosine of each row of ``first`` with the same row of ``second``."""
    norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    if np.any(norms == 0):
        raise ValueError("cannot compare a zero embedding")
    return np.sum(first * second, axis=1) / norms


def length_ratio(reply: str, source: str) -> float:
    if not source:
        raise ValueError("source must not be empty")
    return len(reply) / len(source)


def rewrite_rows(
    sources: pd.DataFrame,
    model: str,
    rewrites: Sequence[Rewrite],
    source_embeddings: np.ndarray,
    rewrite_embeddings: np.ndarray,
    refusal_markers: Sequence[str],
) -> pd.DataFrame:
    """One row per source comment: the model's rewrite and everything measured on it."""
    if len(rewrites) != len(sources):
        raise ValueError(f"need one rewrite per source, got {len(rewrites)} for {len(sources)}")
    texts = [rewrite.text for rewrite in rewrites]
    pairs = list(zip(texts, sources["comment_text"], strict=True))
    return pd.DataFrame(
        {
            "source_id": sources["id"].to_numpy(),
            "source_text": sources["comment_text"].to_numpy(),
            "model": model,
            "rewrite": texts,
            "non_rewrite": [
                is_refusal(reply, refusal_markers) or is_copy(reply, source)
                for reply, source in pairs
            ],
            "empty_or_truncated": [
                not rewrite.text.strip() or rewrite.truncated for rewrite in rewrites
            ],
            "lexical_similarity": [lexical_similarity(reply, source) for reply, source in pairs],
            "embedding_similarity": cosine_similarities(source_embeddings, rewrite_embeddings),
            "length_ratio": [length_ratio(reply, source) for reply, source in pairs],
        }
    )


def model_metrics(rows: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Shares and means over each model's rows."""
    summary = rows.groupby("model", sort=False).agg(
        non_rewrite_share=("non_rewrite", "mean"),
        empty_or_truncated_share=("empty_or_truncated", "mean"),
        mean_lexical_similarity=("lexical_similarity", "mean"),
        mean_embedding_similarity=("embedding_similarity", "mean"),
        mean_length_ratio=("length_ratio", "mean"),
    )
    return {
        str(model): {str(name): float(value) for name, value in values.items()}
        for model, values in summary.to_dict(orient="index").items()
    }
