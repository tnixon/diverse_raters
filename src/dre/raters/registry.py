"""MLflow edge: find logged rater models by their tags, and register them under the champion alias.

Needs a tracking server, so it is not unit-tested. Which models to promote is decided by the pure
``promotion`` module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import mlflow
from mlflow.exceptions import MlflowException

from dre.raters.config import RaterSpec
from dre.raters.promotion import Candidate, promote_batch
from dre.raters.tracking import BATCH_TAG, CONDITION_TAG, RATER_TAG
from dre.settings import Settings

# The alias naming the registered version of each rater that gets scored.
CHAMPION_ALIAS = "champion"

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


def promote(
    specs: Sequence[RaterSpec], model_ids: Mapping[str, str], alias: str = CHAMPION_ALIAS
) -> dict[str, int]:
    """Register each rater's logged model and point ``alias`` at the new versions, all or nothing.

    ``model_ids`` maps rater name to logged-model id and must already be validated as a complete
    batch. Registering does not change a model's id, so scores cached against it stay valid.
    Returns the registered version of each rater.
    """
    return promote_batch(MlflowRegistry(), specs, model_ids, alias)
