"""GPU entry point: compare the untuned candidates on the sample an export run holds.

    python -m dre.policy.run_comparison --export-run-id <id>

Run from a clean clone of the repo on a GPU machine with ``DRE_WORK_DIR``, ``DRE_IMAGE``,
``DATABRICKS_HOST`` and ``DATABRICKS_TOKEN`` set. Needs the ``train`` extra and a GPU, so it is not
unit-tested; its decisions live in ``dre.policy.checkpoint`` and ``dre.remote``. Started again with
the same key, it resumes the same MLflow run from its checkpoints.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import pandas as pd

from dre.data.download import sha256_file
from dre.policy.checkpoint import (
    check_export_matches,
    is_candidate_done,
    is_complete,
    load_candidate,
    mark_complete,
    save_candidate,
    save_run_id,
    saved_run_id,
)
from dre.policy.comparison import chat_messages, model_metrics, rewrite_rows
from dre.policy.config import PolicyComparisonConfig, load_policy_comparison_config
from dre.policy.export import SOURCES_ARTIFACT
from dre.policy.tracking import (
    log_candidate,
    log_comparison_inputs,
    log_comparison_results,
    log_machine,
    results_published,
)
from dre.raters.training import ensure_base_model
from dre.remote.checkpoint import run_directory, run_key
from dre.remote.environment import (
    cap_threads,
    image_tag,
    require_databricks_credentials,
    work_directory,
)
from dre.remote.git import repo_commit, tag_run_with_commit
from dre.remote.handoff import load_frame
from dre.settings import Settings, configure_mlflow

STEP = "policy_comparison"
REPO = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO / "conf" / "policy_comparison.yaml"


def _generate_missing(
    config: PolicyComparisonConfig,
    sources: pd.DataFrame,
    directories: dict[str, Path],
    checkpoint_directory: Path,
) -> None:
    from dre.policy.generation import generate_rewrites, release_gpu_memory
    from dre.policy.trainer_check import check_one_step

    comments = sources["comment_text"].tolist()
    conversations = [
        chat_messages(comment, config.system_prompt, config.user_template) for comment in comments
    ]
    for name, directory in directories.items():
        if is_candidate_done(checkpoint_directory, name):
            print(name, "resumed from checkpoint")
            continue
        generation = generate_rewrites(directory, conversations, config.generation, config.seed)
        release_gpu_memory()
        check = check_one_step(directory, comments, config)
        save_candidate(checkpoint_directory, name, generation, check)
        print(name, "trainer check:", "pass" if check.passed else check.error)


def _log_results(
    config: PolicyComparisonConfig,
    sources: pd.DataFrame,
    directories: dict[str, Path],
    checkpoint_directory: Path,
    embedder_directory: Path,
) -> pd.DataFrame:
    """Log every candidate once, from its checkpoint, so a resumed run never logs one twice."""
    from dre.policy.embedding import embed

    source_embeddings = embed(sources["comment_text"].tolist(), embedder_directory)
    frames = []
    for name in directories:
        generation, check = load_candidate(checkpoint_directory, name)
        log_candidate(name, generation, check)
        rewrite_texts = [rewrite.text for rewrite in generation.rewrites]
        frames.append(
            rewrite_rows(
                sources,
                name,
                generation.rewrites,
                source_embeddings,
                embed(rewrite_texts, embedder_directory),
                config.refusal_markers,
            )
        )
    rows = pd.concat(frames, ignore_index=True)
    metrics = model_metrics(rows)
    log_comparison_results(rows, metrics)
    print(pd.DataFrame(metrics).T.to_string())
    return rows


def run(export_run_id: str) -> str:
    thread_cap = cap_threads()
    import torch  # only after the thread cap is set

    require_databricks_credentials()
    work = work_directory()
    image = image_tag()
    commit = repo_commit(REPO)
    config = load_policy_comparison_config(CONFIG_PATH)
    config_sha256 = sha256_file(CONFIG_PATH)
    configure_mlflow(Settings.from_env())

    check_export_matches(mlflow.get_run(export_run_id).data.params, config, config_sha256)
    sources = load_frame(export_run_id, SOURCES_ARTIFACT)

    key = run_key(STEP, config_sha256, config.seed, commit, export_run_id)
    checkpoint_directory = run_directory(work, key)
    existing_run_id = saved_run_id(checkpoint_directory)
    if existing_run_id and is_complete(checkpoint_directory):
        raise RuntimeError(f"run {existing_run_id} with key {key} already finished")

    models_directory = work / "models"
    directories = {
        candidate.name: ensure_base_model(models_directory, candidate)
        for candidate in config.candidates
    }
    embedder_directory = ensure_base_model(models_directory, config.embedding_model)

    with (
        mlflow.start_run(run_id=existing_run_id)
        if existing_run_id
        else mlflow.start_run(run_name=STEP)
    ) as active:
        save_run_id(checkpoint_directory, active.info.run_id)
        log_comparison_inputs(config, CONFIG_PATH, sources, export_run_id)
        tag_run_with_commit(commit)
        log_machine(export_run_id, image, torch.cuda.get_device_name(0), thread_cap)
        _generate_missing(config, sources, directories, checkpoint_directory)
        if not results_published(active.info.run_id):
            _log_results(config, sources, directories, checkpoint_directory, embedder_directory)
        mark_complete(checkpoint_directory)
    print("git commit:", commit)
    print("run_id:", active.info.run_id)
    return str(active.info.run_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export-run-id", required=True, help="the policy_comparison_export run")
    run(parser.parse_args().export_run_id)


if __name__ == "__main__":
    main()
