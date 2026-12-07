import pytest

from dre.remote.environment import (
    ENV_IMAGE,
    ENV_WORK_DIR,
    cap_threads,
    cpu_limit,
    image_tag,
    require_databricks_credentials,
    work_directory,
)


def test_cpu_limit_unlimited_uses_host_cpus() -> None:
    assert cpu_limit("max 100000", 32) == 32


def test_cpu_limit_divides_quota_by_period() -> None:
    assert cpu_limit("400000 100000", 32) == 4


def test_cpu_limit_never_exceeds_host_or_drops_below_one() -> None:
    assert cpu_limit("6400000 100000", 8) == 8
    assert cpu_limit("50000 100000", 8) == 1


def test_work_directory_and_image_are_required() -> None:
    with pytest.raises(RuntimeError, match=ENV_WORK_DIR):
        work_directory({})
    with pytest.raises(RuntimeError, match=ENV_IMAGE):
        image_tag({})
    assert str(work_directory({ENV_WORK_DIR: "/workspace"})) == "/workspace"


def test_databricks_credentials_name_the_missing_variable_without_values() -> None:
    with pytest.raises(RuntimeError, match="DATABRICKS_TOKEN") as error:
        require_databricks_credentials({"DATABRICKS_HOST": "https://example"})
    assert "https://example" not in str(error.value)


def test_cap_threads_sets_every_pool_to_the_returned_limit() -> None:
    environ: dict[str, str] = {}
    limit = cap_threads(environ)
    assert limit >= 1
    assert environ["OMP_NUM_THREADS"] == str(limit)
    assert environ["MKL_NUM_THREADS"] == str(limit)
    assert environ["TOKENIZERS_PARALLELISM"] == "false"
