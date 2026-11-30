from itertools import combinations

import pytest

from dre.raters.ensemble import draw_raters, ensemble_score, subset_score

RATERS = ["a", "b", "c", "d", "e"]
SCORES = {"a": 0.1, "b": 0.3, "c": 0.5, "d": 0.7, "e": 0.9}


def test_draw_is_deterministic_and_ignores_input_order():
    first = draw_raters(RATERS, 3, key="text-1", seed=7)
    assert draw_raters(RATERS, 3, key="text-1", seed=7) == first
    assert draw_raters(list(reversed(RATERS)), 3, key="text-1", seed=7) == first
    assert len(first) == 3
    assert set(first) <= set(RATERS)


def test_draw_varies_with_key_and_seed():
    by_key = {draw_raters(RATERS, 2, key=f"text-{i}", seed=7) for i in range(50)}
    by_seed = {draw_raters(RATERS, 2, key="text-1", seed=seed) for seed in range(50)}
    assert len(by_key) > 1
    assert len(by_seed) > 1


def test_drawing_every_rater_gives_the_full_mean_and_no_spread():
    result = ensemble_score(SCORES, m=5, key="text-1", seed=7)
    assert result.mean == pytest.approx(0.5)
    assert result.raters == tuple(RATERS)
    assert subset_score({"a": 0.4, "b": 0.4}, ["a", "b"]).spread == 0.0


def test_spread_is_the_population_standard_deviation():
    assert subset_score(SCORES, ["a", "e"]).spread == pytest.approx(0.4)


def test_mean_over_all_subsets_equals_the_full_mean():
    full_mean = sum(SCORES.values()) / len(SCORES)
    for m in range(1, len(RATERS) + 1):
        means = [subset_score(SCORES, subset).mean for subset in combinations(RATERS, m)]
        assert sum(means) / len(means) == pytest.approx(full_mean)


def test_sampled_draws_are_unbiased_and_use_every_rater_evenly():
    keys = [f"text-{i}" for i in range(4000)]
    draws = [ensemble_score(SCORES, m=2, key=key, seed=7) for key in keys]
    assert sum(draw.mean for draw in draws) / len(draws) == pytest.approx(0.5, abs=0.01)
    for rater in RATERS:
        share = sum(rater in draw.raters for draw in draws) / len(draws)
        assert share == pytest.approx(2 / 5, abs=0.03)


@pytest.mark.parametrize("m", [0, 6, -1])
def test_m_outside_one_to_n_fails(m):
    with pytest.raises(ValueError):
        draw_raters(RATERS, m, key="text-1", seed=7)


def test_duplicate_rater_names_fail():
    with pytest.raises(ValueError):
        draw_raters(["a", "a", "b"], 2, key="text-1", seed=7)


@pytest.mark.parametrize("subset", [[], ["a", "a"]])
def test_empty_or_repeated_subsets_fail(subset):
    with pytest.raises(ValueError):
        subset_score(SCORES, subset)


def test_missing_scores_fail():
    with pytest.raises(ValueError):
        subset_score({"a": 0.1}, ["a", "b"])
