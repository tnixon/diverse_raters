# Databricks notebook source
# MAGIC %md
# MAGIC # 07 Policy comparison: export
# MAGIC Samples `curated.jigsaw_search_sources` and logs the sample, with its Delta version, as the
# MAGIC `policy_comparison_export` MLflow run. Runs on CPU serverless.
# MAGIC
# MAGIC The comparison itself needs a GPU and runs on a rented machine, from one command given
# MAGIC the run id printed below (see "Working on a kept pod" in the README).
# MAGIC
# MAGIC - No table is written: the rewrites are the comparison run's `rewrites.json`.
# MAGIC - No rater scores anything. The trainer check's reward is a stand-in.

# COMMAND ----------

import os
import sys

# The repo is a Databricks Git folder: make src/ importable without installing.
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from pathlib import Path

from dre.policy.config import load_policy_comparison_config
from dre.policy.export import export_comparison_sample
from dre.settings import Settings, configure_mlflow

repo = Path(os.getcwd()).parent
config_path = repo / "conf" / "policy_comparison.yaml"
config = load_policy_comparison_config(config_path)
settings = Settings.from_env()
configure_mlflow(settings)

# COMMAND ----------

export_run_id = export_comparison_sample(spark, settings, config, config_path)
print("on the GPU machine: python -m dre.policy.run_comparison --export-run-id", export_run_id)
