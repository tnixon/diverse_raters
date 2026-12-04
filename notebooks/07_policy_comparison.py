# Databricks notebook source
# MAGIC %md
# MAGIC # 07 Policy comparison
# MAGIC Rewrites one sample of `curated.jigsaw_search_sources` with every untuned candidate in
# MAGIC `conf/policy_comparison.yaml`, checks each takes one GRPO step, and logs one MLflow run.
# MAGIC Read the rewrites below and pick the policy model; nothing here picks it. Run on serverless
# MAGIC GPU with the `train` extra available
# MAGIC (`%pip install "transformers>=5.2" accelerate sentencepiece "trl>=1.19" "peft>=0.18"`).
# MAGIC
# MAGIC - No table is written: the rewrites are the run's `rewrites.json`.
# MAGIC - No rater scores anything. The trainer check's reward is a stand-in.
# MAGIC - Candidate weights are downloaded into the volume once.

# COMMAND ----------

import os
import sys

# The repo is a Databricks Git folder: make src/ importable without installing.
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from pathlib import Path

from dre.policy.config import load_policy_comparison_config
from dre.settings import Settings, configure_mlflow

repo = Path(os.getcwd()).parent
config_path = repo / "conf" / "policy_comparison.yaml"
config = load_policy_comparison_config(config_path)
settings = Settings.from_env()
configure_mlflow(settings)

# COMMAND ----------

from dre.policy.comparison import chat_messages, sample_sources
from dre.policy.tables import collect_search_sources
from dre.raters.training import ensure_base_model

directories = {
    candidate.name: ensure_base_model(settings, candidate) for candidate in config.candidates
}
embedder_directory = ensure_base_model(settings, config.embedding_model)
sources = sample_sources(collect_search_sources(spark, settings), config.sample_size, config.seed)
comments = sources["comment_text"].tolist()
conversations = [
    chat_messages(comment, config.system_prompt, config.user_template) for comment in comments
]

# COMMAND ----------

import mlflow
import pandas as pd

from dre.data.registration import require_git_commit
from dre.policy.comparison import model_metrics, rewrite_rows
from dre.policy.embedding import embed
from dre.policy.generation import generate_rewrites, release_gpu_memory
from dre.policy.tracking import log_candidate, log_comparison_inputs, log_comparison_results
from dre.policy.trainer_check import check_one_step

with mlflow.start_run(run_name="policy_comparison") as run:
    log_comparison_inputs(spark, settings, config, config_path)
    generations = {}
    checks = {}
    for name, directory in directories.items():
        generations[name] = generate_rewrites(
            directory, conversations, config.generation, config.seed
        )
        release_gpu_memory()
        checks[name] = check_one_step(directory, comments, config)
        log_candidate(name, generations[name], checks[name])
        print(name, "trainer check:", "pass" if checks[name].passed else checks[name].error)

    source_embeddings = embed(comments, embedder_directory)
    rows = pd.concat(
        [
            rewrite_rows(
                sources,
                name,
                result.rewrites,
                source_embeddings,
                embed([rewrite.text for rewrite in result.rewrites], embedder_directory),
                config.refusal_markers,
            )
            for name, result in generations.items()
        ],
        ignore_index=True,
    )
    metrics = model_metrics(rows)
    log_comparison_results(rows, metrics)

print("git commit:", require_git_commit(run.info.run_id))
print("run_id:", run.info.run_id)

# COMMAND ----------

summary = pd.DataFrame(metrics).T
summary["generation_seconds"] = [generations[name].seconds for name in summary.index]
summary["peak_gpu_memory_gb"] = [generations[name].peak_gpu_memory_gb for name in summary.index]
summary["trainer_check_passed"] = [checks[name].passed for name in summary.index]
display(summary.reset_index(names="model"))

# COMMAND ----------

# Rows for one comment sit together, so the models can be read side by side.
display(rows.sort_values(["source_id", "model"]))
