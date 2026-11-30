import pytest

from dre.raters.config import RaterSpec
from dre.raters.promotion import Candidate, batch_models, newest_batch, promote_batch

SPECS = [
    RaterSpec(index=index, partition_id=index, name=f"rater_random_{index}", model_name="unused")
    for index in range(3)
]


def candidate(rater: str, batch: str, created_ms: int = 0) -> Candidate:
    return Candidate(rater, f"model-{rater}-{batch}", batch, created_ms)


def full_batch(batch: str, created_ms: int = 0) -> list[Candidate]:
    return [candidate(spec.name, batch, created_ms) for spec in SPECS]


def test_the_newest_batch_is_that_of_the_most_recently_logged_model():
    candidates = [*full_batch("old", created_ms=100), *full_batch("new", created_ms=200)]
    assert newest_batch(candidates) == "new"
    assert newest_batch(list(reversed(candidates))) == "new"


def test_no_candidates_fail():
    with pytest.raises(ValueError):
        newest_batch([])


def test_a_complete_batch_maps_every_rater_to_its_model_in_that_batch():
    candidates = [*full_batch("old"), *full_batch("new")]
    assert batch_models(candidates, "new", SPECS) == {
        "rater_random_0": "model-rater_random_0-new",
        "rater_random_1": "model-rater_random_1-new",
        "rater_random_2": "model-rater_random_2-new",
    }


@pytest.mark.parametrize(
    "candidates",
    [
        full_batch("b")[:-1],
        [*full_batch("b"), candidate("rater_random_1", "b")],
        [*full_batch("b"), candidate("rater_random_9", "b")],
        full_batch("other"),
        [],
    ],
    ids=["missing rater", "duplicate rater", "unexpected rater", "unknown batch", "no candidates"],
)
def test_an_incomplete_or_mismatched_batch_cannot_be_promoted(candidates):
    with pytest.raises(ValueError):
        batch_models(candidates, "b", SPECS)


def test_a_rater_from_another_batch_does_not_complete_the_batch():
    candidates = [*full_batch("b")[:-1], candidate("rater_random_2", "older")]
    with pytest.raises(ValueError, match="missing"):
        batch_models(candidates, "b", SPECS)


class FakeRegistry:
    """In-memory registry that raises on chosen calls, as ``(operation, model_name)`` pairs."""

    def __init__(self, aliases: dict[str, int], fail_on: set[tuple[str, str]] | None = None):
        self.aliases = dict(aliases)
        self.versions: dict[str, int] = {}
        self.fail_on = fail_on or set()

    def _check(self, operation: str, model_name: str) -> None:
        if (operation, model_name) in self.fail_on:
            raise PermissionError(f"{operation} denied for {model_name}")

    def register(self, model_name: str, model_id: str) -> int:
        self._check("register", model_name)
        self.versions[model_name] = self.versions.get(model_name, 0) + 1
        return self.versions[model_name]

    def alias_version(self, model_name: str, alias: str) -> int | None:
        return self.aliases.get(model_name)

    def set_alias(self, model_name: str, alias: str, version: int) -> None:
        self._check("set_alias", model_name)
        self.aliases[model_name] = version

    def delete_alias(self, model_name: str, alias: str) -> None:
        self._check("delete_alias", model_name)
        del self.aliases[model_name]


NAMES = ["rater_random_0", "rater_random_1", "rater_random_2"]
MODEL_IDS = {name: f"model-{name}" for name in NAMES}


def specs_named(names: list[str]) -> list[RaterSpec]:
    return [
        RaterSpec(index=index, partition_id=index, name=name, model_name=f"catalog.models.{name}")
        for index, name in enumerate(names)
    ]


def test_promotion_registers_every_rater_and_points_the_alias_at_the_new_versions():
    registry = FakeRegistry({})
    versions = promote_batch(registry, specs_named(NAMES), MODEL_IDS, "champion")
    assert versions == {name: 1 for name in NAMES}
    assert registry.aliases == {f"catalog.models.{name}": 1 for name in NAMES}


def test_a_failed_registration_leaves_every_alias_as_it_was():
    old = {f"catalog.models.{name}": 4 for name in NAMES}
    registry = FakeRegistry(old, fail_on={("register", "catalog.models.rater_random_1")})
    with pytest.raises(PermissionError):
        promote_batch(registry, specs_named(NAMES), MODEL_IDS, "champion")
    assert registry.aliases == old


def test_a_failed_alias_move_restores_the_aliases_already_moved():
    old = {f"catalog.models.{name}": 4 for name in NAMES}
    registry = FakeRegistry(old, fail_on={("set_alias", "catalog.models.rater_random_2")})
    with pytest.raises(PermissionError):
        promote_batch(registry, specs_named(NAMES), MODEL_IDS, "champion")
    assert registry.aliases == old


def test_a_failed_first_promotion_removes_the_aliases_it_set():
    registry = FakeRegistry({}, fail_on={("set_alias", "catalog.models.rater_random_1")})
    with pytest.raises(PermissionError):
        promote_batch(registry, specs_named(NAMES), MODEL_IDS, "champion")
    assert registry.aliases == {}


def test_a_restore_that_also_fails_names_the_stranded_raters():
    old = {f"catalog.models.{name}": 4 for name in NAMES}
    registry = FakeRegistry(old, fail_on={("set_alias", "catalog.models.rater_random_2")})
    original_set_alias = registry.set_alias

    def set_alias_failing_to_restore(model_name: str, alias: str, version: int) -> None:
        if version == 4:
            raise PermissionError("cannot restore")
        original_set_alias(model_name, alias, version)

    registry.set_alias = set_alias_failing_to_restore  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="rater_random_0") as raised:
        promote_batch(registry, specs_named(NAMES), MODEL_IDS, "champion")
    assert isinstance(raised.value.__cause__, PermissionError)
