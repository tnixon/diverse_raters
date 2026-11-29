# Databricks notebook source
# MAGIC %md
# MAGIC # 03 Partitions
# MAGIC Assigns every training comment to one of k partitions, so one rater can be trained per
# MAGIC partition. Run `02_splits` first.
# MAGIC
# MAGIC - Only comments in `jigsaw_train` are partitioned. Validation and search comments never
# MAGIC   get a partition.
# MAGIC - The partition is a seeded hash of the normalized text, so identical text never lands in
# MAGIC   two partitions.
# MAGIC - `comment_partitions` is long and keyed by scheme. Later schemes add rows to it.
# MAGIC
# MAGIC Safe to rerun after a failure. If the scheme's rows already exist they are kept. Set the
# MAGIC `reload` widget to `true` to rebuild them: do this after changing `conf/partitions.yaml` or
# MAGIC after rebuilding the splits. Other schemes' rows are left alone.

# COMMAND ----------

import os
import sys

# The repo is a Databricks Git folder: make src/ importable without installing.
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from pathlib import Path

from dre.data.config import load_partition_config
from dre.settings import Settings, configure_mlflow

settings = Settings.from_env()
config_path = Path(os.getcwd()).parent / "conf" / "partitions.yaml"
config = load_partition_config(config_path)
configure_mlflow(settings)

dbutils.widgets.dropdown("reload", "false", ["false", "true"], "Rebuild existing partitions")
reload = dbutils.widgets.get("reload") == "true"

# COMMAND ----------

from dre.data import COMMENT_PARTITIONS
from dre.data.tables import check_partitions, partition_sizes, write_partitions
from dre.reload import describe_results, row_counts

results = {COMMENT_PARTITIONS: write_partitions(spark, settings, config, reload)}
check_partitions(spark, settings, config)
print(describe_results(results))

# COMMAND ----------

import mlflow

from dre.data.registration import log_dataset, partition_dataset, require_git_commit

with mlflow.start_run(run_name="partitions") as run:
    mlflow.log_params(
        {"scheme": config.scheme, "k": config.k, "seed": config.seed, "reload": reload}
    )
    mlflow.log_artifact(str(config_path))
    mlflow.log_metrics({f"rows.{table}": rows for table, rows in row_counts(results).items()})
    mlflow.log_metrics(
        {
            f"rows.partition_{partition_id}": rows
            for partition_id, rows in partition_sizes(spark, settings, config).items()
        }
    )
    log_dataset(spark, settings, partition_dataset(settings))

print("git commit:", require_git_commit(run.info.run_id))
print("run_id:", run.info.run_id)
