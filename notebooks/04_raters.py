# Databricks notebook source
# MAGIC %md
# MAGIC # 04 Raters
# MAGIC Trains the toxicity raters a config names, measures each on `jigsaw_validation`, and logs
# MAGIC each to MLflow, tagged with its rater name, condition and this run's training batch. Nothing
# MAGIC is registered: review the metrics, then promote the batch with `05_promote`. Run
# MAGIC `03_partitions` first for partition configs. Run on serverless GPU with the `train` extra
# MAGIC available (`%pip install transformers accelerate sentencepiece`).
# MAGIC
# MAGIC - Pick the config with the `config` widget. A new condition is a new file in `conf/raters/`.
# MAGIC - Raters only ever see comments in the `train` split.
# MAGIC - There is no `reload` here: the base model is downloaded once, and every run trains and
# MAGIC   logs a new batch of models.

# COMMAND ----------

import os
import sys

# The repo is a Databricks Git folder: make src/ importable without installing.
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from pathlib import Path

from dre.data.config import load_partition_config
from dre.raters.config import load_evaluation_config, load_rater_config
from dre.settings import Settings, configure_mlflow

repo = Path(os.getcwd()).parent
rater_configs = sorted(path.name for path in (repo / "conf" / "raters").glob("*.yaml"))
dbutils.widgets.dropdown("config", rater_configs[0], rater_configs, "Rater config")

settings = Settings.from_env()
config_path = repo / "conf" / "raters" / dbutils.widgets.get("config")
evaluation_path = repo / "conf" / "rater_evaluation.yaml"
partitions_path = repo / "conf" / "partitions.yaml"
config = load_rater_config(config_path)
evaluation = load_evaluation_config(evaluation_path)
configure_mlflow(settings)

if config.partitions is not None:
    partition_config = load_partition_config(partitions_path)
    if config.partitions.scheme != partition_config.scheme:
        raise ValueError(f"{config.condition} needs scheme {config.partitions.scheme}")
    out_of_range = [pid for pid in config.partitions.ids if pid >= partition_config.k]
    if out_of_range:
        raise ValueError(f"partition ids {out_of_range} are outside [0, {partition_config.k})")

# COMMAND ----------

from dre.raters.tables import collect_training_comments, collect_validation
from dre.raters.training import ensure_base_model

base_model_directory = ensure_base_model(Path(settings.volume_path) / "models", config.base_model)
training_comments = collect_training_comments(spark, settings, config)
validation = collect_validation(spark, settings)
print(base_model_directory, len(training_comments), len(validation))

# COMMAND ----------

import tempfile
import uuid

from dre.raters.metrics import validation_metrics
from dre.raters.selection import rater_training_rows
from dre.raters.tracking import log_rater_run
from dre.raters.training import predict_scores, train_rater

config_paths = [config_path, evaluation_path] + (
    [partitions_path] if config.partitions is not None else []
)

training_batch = uuid.uuid4().hex
print("training batch:", training_batch)

for spec in config.raters(settings):
    chosen = rater_training_rows(training_comments, spec.partition_id, config.subsample)
    with tempfile.TemporaryDirectory() as output_directory:
        model, tokenizer = train_rater(
            texts=chosen["comment_text"].tolist(),
            labels=chosen["toxicity_mean"].tolist(),
            base_model_directory=base_model_directory,
            training=config.training,
            seed=config.seed,
            output_directory=Path(output_directory),
        )
    scores = predict_scores(
        model, tokenizer, validation["comment_text"].tolist(), config.training.max_length
    )
    metrics = validation_metrics(scores, validation["toxicity_mean"].to_numpy(), evaluation)
    run_id, model_id = log_rater_run(
        spark,
        settings,
        config,
        spec,
        metrics,
        len(chosen),
        config_paths,
        model,
        tokenizer,
        training_batch,
    )
    print(spec.name, run_id, model_id, metrics)
