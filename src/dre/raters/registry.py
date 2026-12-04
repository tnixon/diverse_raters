"""MLflow edge: find logged rater models, register them under the scoring alias, and load them.

Needs a tracking server, so it is not unit-tested. Which models to promote is decided by the pure
``promotion`` module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import mlflow
from mlflow.exceptions import MlflowException

from dre.raters.config import RaterSpec, ResolvedRater
from dre.raters.promotion import Candidate, promote_batch
from dre.raters.tracking import (
    BATCH_TAG,
    CONDITION_TAG,
    RATER_TAG,
    TRAINING_PARAM_PREFIX,
)
from dre.settings import Settings

# What MLflow reports when a registered model has no such alias: the first promotion of a rater.
NO_SUCH_ALIAS_ERROR_CODE = "RESOURCE_DOES_NOT_EXIST"


def find_candidates(settings: Settings, condition: str) -> list[Candidate]:
    """Every logged rater model of ``condition`` in the project experiment."""
    experiment = mlflow.get_experiment_by_name(settings.experiment)
    if experiment is None:
        raise ValueError(f"MLflow experiment {settings.experiment} does not exist")
    logged = mlflow.search_logged_models(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.{CONDITION_TAG} = '{condition}'",
        output_format="list",
    )
    return [
        Candidate(
            rater=model.tags[RATER_TAG],
            model_id=model.model_id,
            training_batch=model.tags[BATCH_TAG],
            created_ms=model.creation_timestamp,
        )
        for model in logged
    ]


class MlflowRegistry:
    """The model registry as ``promotion.Registry`` sees it, backed by MLflow."""

    def __init__(self) -> None:
        self._client = mlflow.MlflowClient()

    def register(self, model_name: str, model_id: str) -> int:
        return int(mlflow.register_model(f"models:/{model_id}", model_name).version)

    def alias_version(self, model_name: str, alias: str) -> int | None:
        try:
            return int(self._client.get_model_version_by_alias(model_name, alias).version)
        except MlflowException as error:
            if error.error_code == NO_SUCH_ALIAS_ERROR_CODE:
                return None
            raise

    def set_alias(self, model_name: str, alias: str, version: int) -> None:
        self._client.set_registered_model_alias(model_name, alias, str(version))

    def delete_alias(self, model_name: str, alias: str) -> None:
        self._client.delete_registered_model_alias(model_name, alias)


def promote(specs: Sequence[RaterSpec], model_ids: Mapping[str, str], alias: str) -> dict[str, int]:
    """Register each rater's logged model and point ``alias`` at the new versions, all or nothing.

    ``model_ids`` maps rater name to logged-model id and must already be validated as a complete
    batch. Registering does not change a model's id, so scores cached against it stay valid.
    Returns the registered version of each rater.
    """
    return promote_batch(MlflowRegistry(), specs, model_ids, alias)


def _trained_max_length(model_id: str) -> int:
    """The truncation length of the run that trained the model, whatever the config says now."""
    run_id = mlflow.get_logged_model(model_id).source_run_id
    if not run_id:
        raise ValueError(f"logged model {model_id} has no training run")
    param = f"{TRAINING_PARAM_PREFIX}max_length"
    params = mlflow.get_run(run_id).data.params
    if param not in params:
        raise ValueError(f"training run {run_id} of model {model_id} has no {param} param")
    return int(params[param])


def resolve_champion(spec: RaterSpec, alias: str) -> ResolvedRater:
    """The registered version ``alias`` points at now."""
    version = mlflow.MlflowClient().get_model_version_by_alias(spec.model_name, alias)
    if not version.model_id:
        raise ValueError(f"{spec.model_name} version {version.version} has no logged model id")
    return ResolvedRater(
        name=spec.name,
        model_name=spec.model_name,
        model_version=int(version.version),
        model_id=version.model_id,
        max_length=_trained_max_length(version.model_id),
    )


def load_rater(rater: ResolvedRater) -> tuple[Any, Any]:
    """The model, on the GPU if there is one, and tokenizer of a resolved version.

    Loaded by version number, so moving the alias mid-run cannot mix versions.
    """
    import torch

    components = mlflow.transformers.load_model(
        f"models:/{rater.model_name}/{rater.model_version}", return_type="components"
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return components["model"].to(device), components["tokenizer"]
