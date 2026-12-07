"""The commit a run was made from. A dirty tree is refused, so it always matches the code."""

from __future__ import annotations

import subprocess
from pathlib import Path

import mlflow

from dre.data.registration import GIT_COMMIT_TAG


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *arguments], check=True, capture_output=True, text=True
    ).stdout.strip()


def repo_commit(repo: Path) -> str:
    if _git(repo, "status", "--porcelain"):
        raise RuntimeError(f"{repo} has uncommitted changes; commit or stash them before the run")
    return _git(repo, "rev-parse", "HEAD")


def tag_run_with_commit(commit: str) -> None:
    """MLflow only records this itself in a Databricks Git folder, so the script sets it."""
    mlflow.set_tag(GIT_COMMIT_TAG, commit)
