"""Pure helpers for resuming the comparison: validate the export, store a finished candidate."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dre.policy.comparison import Rewrite
from dre.policy.config import PolicyComparisonConfig
from dre.policy.export import PARAM_CONFIG_SHA256, PARAM_SAMPLE_SIZE, PARAM_SEED
from dre.policy.generation import GenerationResult
from dre.policy.trainer_check import TrainerCheck
from dre.remote.checkpoint import read_json, write_json_atomic

CANDIDATES_DIRECTORY = "candidates"
RUN_ID_FILE = "mlflow_run_id.json"
COMPLETE_FILE = "complete.json"


def check_export_matches(
    export_params: Mapping[str, str], config: PolicyComparisonConfig, config_sha256: str
) -> None:
    """Fail unless the export was made with this very config, since it fixes the sample."""
    expected = {
        PARAM_SEED: str(config.seed),
        PARAM_SAMPLE_SIZE: str(config.sample_size),
        PARAM_CONFIG_SHA256: config_sha256,
    }
    mismatched = {
        name: (export_params.get(name), value)
        for name, value in expected.items()
        if export_params.get(name) != value
    }
    if mismatched:
        raise ValueError(f"export run does not match this config (export, config): {mismatched}")


def save_candidate(
    run_directory: Path, name: str, generation: GenerationResult, check: TrainerCheck
) -> None:
    write_json_atomic(
        run_directory / CANDIDATES_DIRECTORY / f"{name}.json",
        {
            "rewrites": [
                {"text": rewrite.text, "truncated": rewrite.truncated}
                for rewrite in generation.rewrites
            ],
            "seconds": generation.seconds,
            "generation_peak_gpu_memory_gb": generation.peak_gpu_memory_gb,
            "passed": check.passed,
            "error": check.error,
            "check_peak_gpu_memory_gb": check.peak_gpu_memory_gb,
        },
    )


def load_candidate(run_directory: Path, name: str) -> tuple[GenerationResult, TrainerCheck]:
    saved: dict[str, Any] = read_json(run_directory / CANDIDATES_DIRECTORY / f"{name}.json")
    generation = GenerationResult(
        rewrites=[Rewrite(item["text"], item["truncated"]) for item in saved["rewrites"]],
        seconds=saved["seconds"],
        peak_gpu_memory_gb=saved["generation_peak_gpu_memory_gb"],
    )
    check = TrainerCheck(saved["passed"], saved["error"], saved["check_peak_gpu_memory_gb"])
    return generation, check


def is_candidate_done(run_directory: Path, name: str) -> bool:
    return (run_directory / CANDIDATES_DIRECTORY / f"{name}.json").exists()


def saved_run_id(run_directory: Path) -> str | None:
    path = run_directory / RUN_ID_FILE
    return read_json(path)["run_id"] if path.exists() else None


def save_run_id(run_directory: Path, run_id: str) -> None:
    write_json_atomic(run_directory / RUN_ID_FILE, {"run_id": run_id})


def is_complete(run_directory: Path) -> bool:
    return (run_directory / COMPLETE_FILE).exists()


def mark_complete(run_directory: Path) -> None:
    write_json_atomic(run_directory / COMPLETE_FILE, {})
