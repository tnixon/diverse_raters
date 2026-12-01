"""Which logged raters make up one batch to promote, and how to promote them. No I/O of its own.

A condition is promoted as a whole training batch, so its champions never mix runs and never
miss a rater. The registry it promotes through is passed in, so the sequencing is tested without
MLflow.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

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


class Registry(Protocol):
    """The model registry operations promotion needs."""

    def register(self, model_name: str, model_id: str) -> int:
        """Register the logged model as a new version of ``model_name``; return the version."""

    def alias_version(self, model_name: str, alias: str) -> int | None:
        """The version ``alias`` points at, or None if the alias is not set."""

    def set_alias(self, model_name: str, alias: str, version: int) -> None: ...

    def delete_alias(self, model_name: str, alias: str) -> None: ...


def promote_batch(
    registry: Registry, specs: Sequence[RaterSpec], model_ids: Mapping[str, str], alias: str
) -> dict[str, int]:
    """Register every rater's model, then move ``alias`` onto the new versions, all or nothing.

    Registering comes first and touches no alias, so a failure there (a missing permission, say)
    leaves every champion as it was. Aliases are then moved one by one. If one move fails, the
    aliases already moved are put back, so champions never mix batches. ``model_ids`` must already
    be a validated, complete batch. Returns the new version of each rater.
    """
    versions = {
        spec.name: registry.register(spec.model_name, model_ids[spec.name]) for spec in specs
    }
    previous = {spec.name: registry.alias_version(spec.model_name, alias) for spec in specs}
    moved: list[RaterSpec] = []
    try:
        for spec in specs:
            registry.set_alias(spec.model_name, alias, versions[spec.name])
            moved.append(spec)
    except Exception as error:
        stranded = _restore_aliases(registry, moved, previous, alias)
        if stranded:
            raise RuntimeError(
                f"promotion failed and {alias} could not be restored for {stranded}; "
                "champions may mix batches until fixed by hand"
            ) from error
        raise
    return versions


def _restore_aliases(
    registry: Registry,
    moved: Sequence[RaterSpec],
    previous: Mapping[str, int | None],
    alias: str,
) -> list[str]:
    """Put each moved rater's alias back; return the raters whose alias could not be."""
    stranded: list[str] = []
    for spec in moved:
        try:
            before = previous[spec.name]
            if before is None:
                registry.delete_alias(spec.model_name, alias)
            else:
                registry.set_alias(spec.model_name, alias, before)
        except Exception:
            stranded.append(spec.name)
    return stranded
