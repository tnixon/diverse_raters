from pathlib import Path

import pytest

from dre.policy.checkpoint import (
    check_export_matches,
    is_candidate_done,
    is_complete,
    load_candidate,
    mark_complete,
    save_candidate,
    save_run_id,
    saved_run_id,
)
from dre.policy.comparison import Rewrite
from dre.policy.config import PolicyComparisonConfig, load_policy_comparison_config
from dre.policy.generation import GenerationResult
from dre.policy.trainer_check import TrainerCheck

CONFIG_PATH = Path(__file__).resolve().parents[1] / "conf" / "policy_comparison.yaml"
SHA = "a" * 64


def config() -> PolicyComparisonConfig:
    return load_policy_comparison_config(CONFIG_PATH)


def export_params(**changes: str) -> dict[str, str]:
    current = config()
    return {
        "seed": str(current.seed),
        "sample_size": str(current.sample_size),
        "config_sha256": SHA,
    } | changes


def test_matching_export_passes() -> None:
    check_export_matches(export_params(), config(), SHA)


@pytest.mark.parametrize("name", ["seed", "sample_size", "config_sha256"])
def test_export_with_a_different_value_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        check_export_matches(export_params(**{name: "other"}), config(), SHA)


def test_export_missing_a_parameter_is_refused() -> None:
    params = export_params()
    del params["seed"]
    with pytest.raises(ValueError, match="seed"):
        check_export_matches(params, config(), SHA)


def test_a_saved_candidate_loads_back_equal(tmp_path: Path) -> None:
    generation = GenerationResult([Rewrite("a rewrite", False), Rewrite("cut", True)], 1.5, 12.25)
    check = TrainerCheck(False, "out of memory", 20.5)
    assert not is_candidate_done(tmp_path, "model")
    save_candidate(tmp_path, "model", generation, check)
    assert is_candidate_done(tmp_path, "model")
    assert load_candidate(tmp_path, "model") == (generation, check)


def test_run_id_and_completion_are_remembered(tmp_path: Path) -> None:
    assert saved_run_id(tmp_path) is None
    assert not is_complete(tmp_path)
    save_run_id(tmp_path, "abc")
    mark_complete(tmp_path)
    assert saved_run_id(tmp_path) == "abc"
    assert is_complete(tmp_path)
