# Databricks notebook source
# MAGIC %md
# MAGIC # 05 Promote
# MAGIC Registers one training batch of a condition's raters as
# MAGIC `diverse_raters.models.rater_<condition>_<i>` and points the alias set in
# MAGIC `conf/scoring.yaml` at each new version. Run `04_raters` first, and review its metrics
# MAGIC before promoting. No GPU needed.
# MAGIC
# MAGIC - Pick the config with the `config` widget. Leave `training_batch` blank for the newest
# MAGIC   batch, or paste the batch id `04_raters` printed.
# MAGIC - A batch is promoted whole. If it lacks a rater of the config, or holds one twice, the
# MAGIC   notebook fails before registering anything.
# MAGIC - Cached scores are keyed on the registered version, so promoting a batch again means the
# MAGIC   next scoring run scores its texts again.
# MAGIC - The cell that registers is the last but one. Everything before it only reads.

# COMMAND ----------

import os
import sys

# The repo is a Databricks Git folder: make src/ importable without installing.
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from pathlib import Path

from dre.raters.config import load_rater_config, load_scoring_config
from dre.settings import Settings, configure_mlflow

repo = Path(os.getcwd()).parent
rater_configs = sorted(path.name for path in (repo / "conf" / "raters").glob("*.yaml"))
dbutils.widgets.dropdown("config", rater_configs[0], rater_configs, "Rater config")
dbutils.widgets.text("training_batch", "", "Training batch (blank: newest)")

settings = Settings.from_env()
config_path = repo / "conf" / "raters" / dbutils.widgets.get("config")
scoring_path = repo / "conf" / "scoring.yaml"
config = load_rater_config(config_path)
alias = load_scoring_config(scoring_path).alias
specs = config.raters(settings)
configure_mlflow(settings)

# COMMAND ----------

from dre.raters.promotion import batch_models, newest_batch
from dre.raters.registry import find_candidates

candidates = find_candidates(settings, config.condition)
training_batch = dbutils.widgets.get("training_batch").strip() or newest_batch(candidates)
model_ids = batch_models(candidates, training_batch, specs)
print("training batch:", training_batch)
for rater, model_id in model_ids.items():
    print(rater, model_id)

# COMMAND ----------

import mlflow

from dre.data.registration import require_git_commit
from dre.raters.registry import promote

with mlflow.start_run(run_name=f"promote_{config.condition}") as run:
    versions = promote(specs, model_ids, alias)
    mlflow.log_params(
        {
            "condition": config.condition,
            "training_batch": training_batch,
            "alias": alias,
            **{f"model_id.{rater}": model_id for rater, model_id in model_ids.items()},
            **{f"version.{rater}": version for rater, version in versions.items()},
        }
    )
    mlflow.log_artifact(str(config_path))
    mlflow.log_artifact(str(scoring_path))

print("git commit:", require_git_commit(run.info.run_id))
print("run_id:", run.info.run_id)
print(versions)
