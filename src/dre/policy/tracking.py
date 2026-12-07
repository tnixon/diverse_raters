"""MLflow edge: log one candidate comparison to the active run."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.data.pandas_dataset import from_pandas

from dre.data import JIGSAW_SEARCH_SOURCES
from dre.policy.config import PolicyComparisonConfig
from dre.policy.export import SOURCES_CONTEXT
from dre.policy.generation import GenerationResult
from dre.policy.trainer_check import TrainerCheck

REWRITES_ARTIFACT = "rewrites.json"
EXPORT_RUN_ID_TAG = "export_run_id"
# Longest tag value Databricks accepts; a longer error would fail the run after all the GPU work.
_MAX_TAG_LENGTH = 5000


def log_comparison_inputs(
    config: PolicyComparisonConfig, config_path: Path, sources: pd.DataFrame, export_run_id: str
) -> None:
    """Safe to repeat on a resumed run: the checkpoint key fixes every value logged here."""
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
    # The export run holds the table's Delta version; this ties the sample to this run too.
    mlflow.log_input(
        from_pandas(sources, name=JIGSAW_SEARCH_SOURCES),
        context=SOURCES_CONTEXT,
        tags={EXPORT_RUN_ID_TAG: export_run_id},
    )


def log_machine(export_run_id: str, image: str, gpu: str, cpu_thread_cap: int) -> None:
    """Record the input run and the machine; the dataset lineage is on the export run."""
    mlflow.set_tags(
        {
            EXPORT_RUN_ID_TAG: export_run_id,
            "image": image,
            "gpu": gpu,
            "cpu_thread_cap": str(cpu_thread_cap),
        }
    )


def log_candidate(name: str, generation: GenerationResult, check: TrainerCheck) -> None:
    """Log a candidate's costs and trainer check, read from its checkpoint at publication."""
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


def results_published(run_id: str) -> bool:
    """Whether the run already has the rewrites: ``log_table`` would append them a second time."""
    return any(item.path == REWRITES_ARTIFACT for item in MlflowClient().list_artifacts(run_id))
