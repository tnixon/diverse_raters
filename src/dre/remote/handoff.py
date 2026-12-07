"""Pass a table between Databricks and the GPU machine as a Parquet artifact of an MLflow run."""

from __future__ import annotations

import tempfile
from pathlib import Path

import mlflow
import pandas as pd


def log_frame(frame: pd.DataFrame, artifact_name: str) -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / artifact_name
        frame.to_parquet(path, index=False)
        mlflow.log_artifact(str(path))


def load_frame(run_id: str, artifact_name: str) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as directory:
        path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=artifact_name, dst_path=directory
        )
        return pd.read_parquet(path)
