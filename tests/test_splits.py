import pytest

from dre.data.splits import (
    assign_partition,
    assign_split,
    hash_unit,
    is_heldout_annotator,
    normalize_text,
    text_key,
)

FRACTIONS = {"train": 0.8, "validation": 0.1, "search": 0.1}
IDS = [str(i) for i in range(100_000)]


def test_hash_unit_is_deterministic_and_in_range():
    values = [hash_unit(key, "salt") for key in IDS[:1000]]
    assert values == [hash_unit(key, "salt") for key in IDS[:1000]]
    assert all(0 <= value < 1 for value in values)


def test_hash_unit_is_pinned_across_machines():
    # SHA-256 based, so this must never change; if it does, held-out sets have moved.
    assert hash_unit("12345", "salt") == pytest.approx(0.32669845889563315, abs=1e-12)


def test_different_salts_give_different_assignments():
    differing = sum(
        assign_split(key, "a", FRACTIONS) != assign_split(key, "b", FRACTIONS) for key in IDS[:2000]
    )
    assert differing > 500


def test_every_key_gets_one_known_split_with_expected_proportions():
    assignments = [assign_split(key, "salt", FRACTIONS) for key in IDS]
    assert set(assignments) == set(FRACTIONS)
    for name, fraction in FRACTIONS.items():
        assert assignments.count(name) / len(IDS) == pytest.approx(fraction, abs=0.01)


def test_assignment_follows_fraction_order():
    only_last = {"first": 1e-12, "last": 1 - 1e-12}
    assert {assign_split(key, "salt", only_last) for key in IDS[:1000]} == {"last"}


def test_heldout_annotator_fraction_is_respected():
    heldout = sum(is_heldout_annotator(key, "salt", 0.1) for key in IDS)
    assert heldout / len(IDS) == pytest.approx(0.1, abs=0.01)


def test_normalize_text_folds_case_whitespace_and_unicode():
    assert normalize_text("  Hello \n  WORLD\t") == "hello world"
    assert normalize_text("ＦＵＬＬ width") == "full width"


def test_identical_texts_share_a_key_and_therefore_a_split():
    variants = ["You are   right.", "you are right.\n", "YOU ARE RIGHT."]
    assert len({text_key(text) for text in variants}) == 1
    assert len({assign_split(text_key(text), "salt", FRACTIONS) for text in variants}) == 1


def test_different_texts_get_different_keys():
    assert text_key("one") != text_key("two")


def test_partitions_are_deterministic_and_in_range():
    partitions = [assign_partition(key, "salt", 5) for key in IDS[:1000]]
    assert partitions == [assign_partition(key, "salt", 5) for key in IDS[:1000]]
    assert set(partitions) <= set(range(5))


def test_partitions_are_balanced():
    k = 5
    partitions = [assign_partition(key, "salt", k) for key in IDS]
    assert set(partitions) == set(range(k))
    for partition in range(k):
        assert partitions.count(partition) / len(IDS) == pytest.approx(1 / k, abs=0.01)


def test_partition_assignment_is_pinned_across_machines():
    # SHA-256 based, so this must never change; if it does, every rater's training set moves.
    assert assign_partition("12345", "salt", 5) == 1


def test_different_salts_give_different_partitions():
    differing = sum(
        assign_partition(key, "a", 5) != assign_partition(key, "b", 5) for key in IDS[:2000]
    )
    assert differing > 1000


def test_identical_texts_share_a_partition():
    variants = ["You are   right.", "you are right.\n", "YOU ARE RIGHT."]
    assert len({assign_partition(text_key(text), "salt", 5) for text in variants}) == 1


def test_a_hash_that_rounds_up_to_one_stays_in_the_last_partition(monkeypatch):
    monkeypatch.setattr("dre.data.splits.hash_unit", lambda key, salt: 1.0)
    assert assign_partition("any", "salt", 5) == 4


def test_a_partition_count_below_one_is_rejected():
    with pytest.raises(ValueError, match="k must be at least 1"):
        assign_partition("key", "salt", 0)
