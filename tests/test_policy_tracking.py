"""Replaying a killed run's logging, against a throwaway local MLflow store."""

from collections.abc import Iterator
from pathlib import Path

import mlflow
import pandas as pd
import pytest

from dre.policy.config import load_policy_comparison_config
from dre.policy.tracking import (
    EXPORT_RUN_ID_TAG,
    REWRITES_ARTIFACT,
    log_comparison_inputs,
    log_comparison_results,
    results_published,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "conf" / "policy_comparison.yaml"
SOURCES = pd.DataFrame({"id": [1], "text_key": ["key"], "comment_text": ["a comment"]})
ROWS = pd.DataFrame({"source_id": [1], "model": ["m"], "rewrite": ["a rewrite"]})


@pytest.fixture
def run_id(tmp_path: Path) -> Iterator[str]:
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = mlflow.create_experiment("test", artifact_location=(tmp_path / "art").as_uri())
    with mlflow.start_run(experiment_id=experiment) as run:
        yield run.info.run_id
    mlflow.set_tracking_uri(previous)


def test_inputs_can_be_logged_again_on_a_resumed_run(run_id: str) -> None:
    config = load_policy_comparison_config(CONFIG_PATH)
    for _ in range(2):
        log_comparison_inputs(config, CONFIG_PATH, SOURCES, "export")

    run = mlflow.get_run(run_id)
    assert run.data.params["seed"] == str(config.seed)
    [dataset_input] = run.inputs.dataset_inputs
    assert {tag.key: tag.value for tag in dataset_input.tags}[EXPORT_RUN_ID_TAG] == "export"
    assert CONFIG_PATH.name in [item.path for item in mlflow.MlflowClient().list_artifacts(run_id)]


def test_published_results_are_detected_so_they_are_not_appended_twice(run_id: str) -> None:
    for _ in range(2):
        if not results_published(run_id):
            log_comparison_results(ROWS, {"m": {"mean_length_ratio": 1.0}})

    assert results_published(run_id)
    table = mlflow.artifacts.load_dict(f"runs:/{run_id}/{REWRITES_ARTIFACT}")
    assert len(table["data"]) == len(ROWS)
