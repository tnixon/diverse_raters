"""MLflow edge: log one candidate comparison to the active run."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import mlflow
import pandas as pd

from dre.policy.config import PolicyComparisonConfig
from dre.policy.generation import GenerationResult
from dre.policy.trainer_check import TrainerCheck

REWRITES_ARTIFACT = "rewrites.json"
# Longest tag value Databricks accepts; a longer error would fail the run after all the GPU work.
_MAX_TAG_LENGTH = 5000


def log_comparison_inputs(config: PolicyComparisonConfig, config_path: Path) -> None:
    mlflow.log_params(
        {
            "sample_size": config.sample_size,
            "seed": config.seed,
            **{
                f"generation.{name}": value
                for name, value in config.generation.model_dump().items()
            },
            **{
                f"{candidate.name}.{field}": value
                for candidate in config.candidates
                for field, value in candidate.model_dump(exclude={"name"}).items()
            },
            **{
                f"embedding_model.{field}": value
                for field, value in config.embedding_model.model_dump().items()
            },
        }
    )
    mlflow.log_artifact(str(config_path))


def log_machine(export_run_id: str, image: str, gpu: str, cpu_thread_cap: int) -> None:
    """Record the input run and the machine; the dataset lineage is on the export run."""
    mlflow.set_tags(
        {
            "export_run_id": export_run_id,
            "image": image,
            "gpu": gpu,
            "cpu_thread_cap": str(cpu_thread_cap),
        }
    )


def log_candidate(name: str, generation: GenerationResult, check: TrainerCheck) -> None:
    """Log a candidate's costs and trainer check as soon as they exist."""
    mlflow.log_metrics(
        {
            f"{name}.generation_seconds": generation.seconds,
            f"{name}.generation_peak_gpu_memory_gb": generation.peak_gpu_memory_gb,
            f"{name}.trainer_check_passed": float(check.passed),
            f"{name}.trainer_check_peak_gpu_memory_gb": check.peak_gpu_memory_gb,
        }
    )
    if check.error is not None:
        mlflow.set_tag(f"{name}.trainer_check_error", check.error[:_MAX_TAG_LENGTH])


def log_comparison_results(rows: pd.DataFrame, metrics: Mapping[str, Mapping[str, float]]) -> None:
    mlflow.log_metrics(
        {
            f"{model}.{name}": value
            for model, values in metrics.items()
            for name, value in values.items()
        }
    )
    mlflow.log_table(rows, REWRITES_ARTIFACT)
