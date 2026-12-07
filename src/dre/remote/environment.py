"""What a GPU step needs from its machine: a working directory, an image tag, thread caps."""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from pathlib import Path

from dre.settings import ENV_HOST, ENV_TOKEN

ENV_WORK_DIR = "DRE_WORK_DIR"
ENV_IMAGE = "DRE_IMAGE"
CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "RAYON_NUM_THREADS",
)


def require_variable(name: str, environ: MutableMapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    value = env.get(name)
    if not value:
        raise RuntimeError(f"environment variable {name} is not set")
    return value


def work_directory(environ: MutableMapping[str, str] | None = None) -> Path:
    return Path(require_variable(ENV_WORK_DIR, environ))


def image_tag(environ: MutableMapping[str, str] | None = None) -> str:
    return require_variable(ENV_IMAGE, environ)


def require_databricks_credentials(environ: MutableMapping[str, str] | None = None) -> None:
    """Fail before any GPU work if MLflow could not log; never reads the values out."""
    for name in (ENV_HOST, ENV_TOKEN):
        require_variable(name, environ)


def cpu_limit(cpu_max: str, host_cpus: int) -> int:
    """CPUs the container may use, from the text of cgroup v2 ``cpu.max``."""
    quota, period = cpu_max.split()
    if quota == "max":
        return host_cpus
    return max(1, min(host_cpus, int(quota) // int(period)))


def cap_threads(environ: MutableMapping[str, str] | None = None) -> int:
    """Cap thread pools at the container's CPU limit. Call before importing torch.

    A container sees every core of its host, so libraries size their pools too large and thrash
    against the cgroup quota.
    """
    env = os.environ if environ is None else environ
    host_cpus = os.cpu_count() or 1
    limit = host_cpus
    if CGROUP_CPU_MAX.exists():
        limit = cpu_limit(CGROUP_CPU_MAX.read_text(), host_cpus)
    for name in THREAD_VARIABLES:
        env[name] = str(limit)
    env["TOKENIZERS_PARALLELISM"] = "false"
    return limit
