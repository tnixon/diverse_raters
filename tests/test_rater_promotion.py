import pytest

from dre.raters.config import RaterSpec
from dre.raters.promotion import Candidate, batch_models, newest_batch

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
