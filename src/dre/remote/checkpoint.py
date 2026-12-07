"""Where a step keeps its checkpoints, and a key that never lets two runs share a directory."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

_HASH_LENGTH = 8


def run_key(step: str, config_sha256: str, seed: int, commit: str, input_run_id: str) -> str:
    """The same key resumes a run; any change of config, seed, code or input starts afresh."""
    return (
        f"{step}-{config_sha256[:_HASH_LENGTH]}-s{seed}"
        f"-{commit[:_HASH_LENGTH]}-{input_run_id[:_HASH_LENGTH]}"
    )


def run_directory(work_directory: Path, key: str) -> Path:
    return work_directory / "checkpoints" / key


def write_json_atomic(path: Path, content: Any) -> None:
    """A run killed mid-write leaves the old file, never half a new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(content))
    os.replace(temporary, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())
