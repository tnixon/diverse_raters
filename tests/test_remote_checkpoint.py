import json
import subprocess
from pathlib import Path

import pytest

from dre.remote.checkpoint import read_json, run_directory, run_key, write_json_atomic
from dre.remote.git import repo_commit


def key(**changes: object) -> str:
    arguments: dict = {
        "step": "policy_comparison",
        "config_sha256": "a" * 64,
        "seed": 7,
        "commit": "b" * 40,
        "input_run_id": "c" * 32,
    }
    return run_key(**(arguments | changes))


def test_same_inputs_give_the_same_key() -> None:
    assert key() == key()


@pytest.mark.parametrize(
    "change",
    [
        {"step": "scores"},
        {"config_sha256": "d" * 64},
        {"seed": 8},
        {"commit": "e" * 40},
        {"input_run_id": "f" * 32},
    ],
)
def test_any_change_gives_a_new_key(change: dict) -> None:
    assert key(**change) != key()


def test_runs_with_different_keys_never_share_a_directory(tmp_path: Path) -> None:
    assert run_directory(tmp_path, key()) != run_directory(tmp_path, key(seed=8))


def test_write_json_atomic_round_trips_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "state.json"
    write_json_atomic(path, {"a": 1})
    assert read_json(path) == {"a": 1}
    assert [item.name for item in path.parent.iterdir()] == ["state.json"]


def test_write_json_atomic_keeps_the_old_file_when_serialising_fails(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    write_json_atomic(path, {"a": 1})
    with pytest.raises(TypeError):
        write_json_atomic(path, {"a": object()})
    assert json.loads(path.read_text()) == {"a": 1}


def _git(repo: Path, *arguments: str) -> None:
    subprocess.run(["git", "-C", str(repo), *arguments], check=True, capture_output=True)


def _repository(path: Path) -> Path:
    _git(path, "init", "-q")
    (path / "file.txt").write_text("one")
    _git(path, "add", "file.txt")
    _git(path, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "x")
    return path


def test_repo_commit_returns_head_of_a_clean_tree(tmp_path: Path) -> None:
    assert len(repo_commit(_repository(tmp_path))) == 40


def test_repo_commit_refuses_a_dirty_tree(tmp_path: Path) -> None:
    repo = _repository(tmp_path)
    (repo / "file.txt").write_text("two")
    with pytest.raises(RuntimeError, match="uncommitted"):
        repo_commit(repo)
