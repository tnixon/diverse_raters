"""Pure m-of-n rater draws. No I/O: the caller supplies cached scores and decides what to do."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from dre.data.splits import hash_unit


@dataclass(frozen=True)
class EnsembleScore:
    """The raters drawn for one key, and the mean and spread of their scores."""

    raters: tuple[str, ...]
    mean: float
    spread: float


def draw_raters(raters: Sequence[str], m: int, key: str, seed: int) -> tuple[str, ...]:
    """Pick ``m`` of the ``raters`` for ``key``, the same way on every run.

    Each rater is ranked by a seeded hash of the key and its name, and the lowest ``m`` are kept.
    Hashes are uniform and independent, so every m-subset is equally likely across keys, and the
    result does not depend on the order ``raters`` is given in.
    """
    if len(set(raters)) != len(raters):
        raise ValueError(f"rater names must be unique, got {list(raters)}")
    if not 1 <= m <= len(raters):
        raise ValueError(f"m must be between 1 and {len(raters)}, got {m}")
    salt = f"{seed}:raters"
    ranked = sorted(raters, key=lambda rater: (hash_unit(f"{key}:{rater}", salt), rater))
    return tuple(sorted(ranked[:m]))


def subset_score(scores: Mapping[str, float], subset: Sequence[str]) -> EnsembleScore:
    """Mean and population standard deviation of the named raters' scores."""
    if not subset:
        raise ValueError("a subset needs at least one rater")
    if len(set(subset)) != len(subset):
        raise ValueError(f"subset raters must be unique, got {list(subset)}")
    missing = set(subset) - set(scores)
    if missing:
        raise ValueError(f"no score for raters {sorted(missing)}")
    values = np.array([scores[rater] for rater in subset], dtype=float)
    return EnsembleScore(tuple(subset), float(values.mean()), float(values.std()))


def ensemble_score(scores: Mapping[str, float], m: int, key: str, seed: int) -> EnsembleScore:
    """Draw ``m`` of the raters in ``scores`` for ``key`` and summarize their scores."""
    return subset_score(scores, draw_raters(list(scores), m, key, seed))
