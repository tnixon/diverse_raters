# Databricks notebook source
# MAGIC %md
# MAGIC # 06 Scores
# MAGIC Scores `curated.jigsaw_validation` with the champion of every rater named in
# MAGIC `conf/scoring.yaml`, and logs the validation report to MLflow. Run `05_promote` for each
# MAGIC condition first. Run on serverless GPU with the `train` extra available
# MAGIC (`%pip install transformers accelerate sentencepiece`).
# MAGIC
# MAGIC - `results.scores` is an append-only inference table, so there is no `reload`. A text a
# MAGIC   logged model has already scored is skipped; a newly trained model scores it again.
# MAGIC - Each model truncates texts at the `max_length` its training run logged.
# MAGIC - The held-out rater is reported alone and never enters a mean.

# COMMAND ----------

import os
import sys

# The repo is a Databricks Git folder: make src/ importable without installing.
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from pathlib import Path

from dre.raters.config import (
    load_evaluation_config,
    load_rater_config,
    load_scoring_config,
    report_groups,
)
from dre.settings import Settings, configure_mlflow

repo = Path(os.getcwd()).parent
scoring_path = repo / "conf" / "scoring.yaml"
evaluation_path = repo / "conf" / "rater_evaluation.yaml"
scoring = load_scoring_config(scoring_path)
evaluation = load_evaluation_config(evaluation_path)
rater_paths = [repo / "conf" / "raters" / name for name in scoring.rater_configs]
configs = [load_rater_config(path) for path in rater_paths]

settings = Settings.from_env()
groups = report_groups(configs, settings)
configure_mlflow(settings)

# COMMAND ----------

from dre.raters.registry import resolve_champion
from dre.raters.tables import collect_validation

raters = [
    resolve_champion(spec, scoring.alias)
    for config in configs
    for spec in config.raters(settings)
]
validation = collect_validation(spark, settings)
texts = validation.rename(columns={"comment_text": "text"})
for rater in raters:
    print(rater.name, rater.model_version, rater.model_id, rater.max_length)
print(len(validation), "validation comments")

# COMMAND ----------

import mlflow

from dre.data.registration import require_git_commit
from dre.raters.report import ensemble_report
from dre.raters.score_table import read_scores
from dre.raters.scores import text_id, wide_scores
from dre.raters.scoring import score_texts
from dre.raters.tracking import log_scoring_params, log_scoring_results

with mlflow.start_run(run_name="score_validation") as run:
    log_scoring_params(
        raters, scoring.alias, scoring.chunk_size, [scoring_path, evaluation_path, *rater_paths]
    )
    appended = score_texts(spark, settings, texts, raters, scoring.chunk_size, run.info.run_id)
    text_ids = texts["text"].map(text_id).tolist()
    wide = wide_scores(read_scores(spark, settings, raters, text_ids), text_ids, raters)
    report = ensemble_report(wide, texts["toxicity_mean"].to_numpy(), groups, evaluation)
    log_scoring_results(spark, settings, appended, report)

print("git commit:", require_git_commit(run.info.run_id))
print("run_id:", run.info.run_id)
print("appended:", appended)
for name, value in report.items():
    print(name, value)
