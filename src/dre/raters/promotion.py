"""Pure choice of which logged raters make up one batch to promote. No I/O.

A condition is promoted as a whole training batch, so its champions never mix runs and never
miss a rater.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from dre.raters.config import RaterSpec


@dataclass(frozen=True)
class Candidate:
    """One logged rater model, as found by its tags."""

    rater: str
    model_id: str
    training_batch: str
    created_ms: int


def newest_batch(candidates: Sequence[Candidate]) -> str:
    """The training batch of the most recently logged candidate."""
    if not candidates:
        raise ValueError("no logged raters found for this condition")
    return max(candidates, key=lambda candidate: candidate.created_ms).training_batch


def batch_models(
    candidates: Sequence[Candidate], batch: str, specs: Sequence[RaterSpec]
) -> dict[str, str]:
    """Map each rater name to its logged model id for ``batch``, only if the batch is complete.

    Raises when the batch is missing a rater of the config, holds one twice, or holds a rater the
    config does not name, so a half-trained or mismatched batch cannot be promoted.
    """
    in_batch = [candidate for candidate in candidates if candidate.training_batch == batch]
    if not in_batch:
        raise ValueError(f"no logged raters in training batch {batch}")
    counts = Counter(candidate.rater for candidate in in_batch)
    expected = {spec.name for spec in specs}
    duplicated = sorted(rater for rater, count in counts.items() if count > 1)
    missing = sorted(expected - set(counts))
    unexpected = sorted(set(counts) - expected)
    if duplicated or missing or unexpected:
        raise ValueError(
            f"training batch {batch} is not the config's raters: "
            f"missing {missing}, unexpected {unexpected}, duplicated {duplicated}"
        )
    return {candidate.rater: candidate.model_id for candidate in in_batch}
