# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "kaggle",
#   "huggingface_hub",
#   "pyyaml",
#   "kagglehub",
# ]
# ///
# MAGIC %md
# MAGIC # 01 Ingest and profile
# MAGIC Downloads Jigsaw Civil Comments (individual annotations) and Measuring Hate Speech into the
# MAGIC `raw.downloads` volume, parses them into Delta tables, and profiles the annotators and
# MAGIC duplicate text. No split exists after this notebook. Read the `data_profile` run, then set
# MAGIC `heldout_annotator_fraction` and `min_heldout_annotations` in `conf/data.yaml` before
# MAGIC running `02_splits`.
# MAGIC
# MAGIC Prerequisites: accept the Kaggle competition rules, and store the Kaggle API token in the
# MAGIC secret scope named in `conf/data.yaml`.
# MAGIC
# MAGIC Safe to rerun after a failure. A file or table that already exists is kept, and only
# MAGIC missing ones are built. Set the `reload` widget to `true` to download and rebuild
# MAGIC everything: do this after changing the source files or their pinned revisions. If you
# MAGIC reload here, rerun `02_splits` with `reload` too, because its tables are built from these.

# COMMAND ----------

# MAGIC %pip install kagglehub huggingface_hub pyyaml

# COMMAND ----------

import os
import sys

# The repo is a Databricks Git folder: make src/ importable without installing.
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

from pathlib import Path

from dre.data.config import load_data_config
from dre.settings import Settings, configure_mlflow

settings = Settings.from_env()
config_path = Path(os.getcwd()).parent / "conf" / "data.yaml"
config = load_data_config(config_path)
configure_mlflow(settings)

dbutils.widgets.dropdown("reload", "false", ["false", "true"], "Re-download and rebuild existing")
reload = dbutils.widgets.get("reload") == "true"

# COMMAND ----------

from dre.data.download import (
    download_huggingface_file,
    download_kaggle_file,
    sha256_file,
    volume_files,
)

files = volume_files(settings, config)
kaggle_token = dbutils.secrets.get(config.kaggle.secret_scope, config.kaggle.token_key)

downloaded = {
    name: download_kaggle_file(config.kaggle.competition, files[name], kaggle_token, reload)
    for name in ("jigsaw_comments", "jigsaw_annotations")
}
downloaded["mhs"] = download_huggingface_file(
    config.huggingface.repo_id, config.huggingface.revision, files["mhs"], reload
)
print({name: "downloaded" if fetched else "kept" for name, fetched in downloaded.items()})
checksums = {name: sha256_file(path) for name, path in files.items()}
print(checksums)

# COMMAND ----------

from dre.data.tables import profile_inputs, write_bronze_tables
from dre.reload import describe_results, row_counts

bronze_results = write_bronze_tables(spark, settings, files, reload)
print(describe_results(bronze_results))
bronze_counts = row_counts(bronze_results)
labels_per_worker, texts_by_id_count = profile_inputs(spark, settings)

# COMMAND ----------

import mlflow

from dre.data.profile import duplicate_text_summary, heldout_label_share, worker_volume_summary

profile = {
    "bronze_row_counts": bronze_counts,
    "worker_volume": worker_volume_summary(labels_per_worker),
    "heldout_if_fraction": heldout_label_share(
        labels_per_worker, config.annotator_salt, config.candidate_heldout_fractions
    ),
    "duplicate_text": duplicate_text_summary(texts_by_id_count),
}

with mlflow.start_run(run_name="data_profile") as run:
    mlflow.log_params(
        {"seed": config.seed, "mhs_revision": config.huggingface.revision, "reload": reload}
    )
    mlflow.log_params({f"sha256.{name}": digest for name, digest in checksums.items()})
    mlflow.log_dict(profile, "profile.json")

print(profile)
print("run_id:", run.info.run_id)

# COMMAND ----------

import matplotlib.pyplot as plt
import pandas as pd


def as_series(x):
    """Coerce profiler output (Series or single-column DataFrame) to a Series."""
    if isinstance(x, pd.DataFrame):
        x = x.iloc[:, 0]
    return pd.Series(x)


report_parts = []

# -----------------------------------------------------------------------------
# 1. Bronze table row counts
# -----------------------------------------------------------------------------
try:
    counts = pd.Series(bronze_counts).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_ylabel("rows")
    ax.set_title("Bronze table row counts")
    ax.tick_params(axis="x", rotation=30, ha="right")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    display(fig)
    plt.close(fig)
    report_parts.append("Bronze row counts:\n" + counts.to_string())
except Exception as e:
    print(f"Skipping bronze row-count chart: {e}")

# -----------------------------------------------------------------------------
# 2. Annotations per annotator (worker volume)
# -----------------------------------------------------------------------------
try:
    worker_counts = as_series(labels_per_worker).sort_values(ascending=False)
    display(worker_counts.describe().to_frame("annotations_per_worker"))

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(worker_counts, bins=50, log=True)
    ax.set_xlabel("annotations per annotator")
    ax.set_ylabel("number of annotators (log)")
    ax.set_title("Annotator volume distribution (log y)")
    plt.tight_layout()
    display(fig)
    plt.close(fig)

    head = worker_counts.head(10)
    print("Top 10 most active annotators:")
    display(head.to_frame("annotations"))
    report_parts.append(
        "Worker volume percentiles:\n"
        + worker_counts.quantile([0.25, 0.5, 0.75, 0.9, 0.99]).to_string()
    )
except Exception as e:
    print(f"Skipping worker-volume charts: {e}")

# -----------------------------------------------------------------------------
# 3. Held-out label share vs candidate held-out annotator fraction
# -----------------------------------------------------------------------------
try:
    heldout = pd.Series(profile["heldout_if_fraction"]).sort_index()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(heldout.index, heldout.values, marker="o")
    ax.set_xlabel("held-out annotator fraction")
    ax.set_ylabel("share of labels held out")
    ax.set_title("Label share removed per held-out annotator fraction")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    display(fig)
    plt.close(fig)
    report_parts.append("Held-out label share by fraction:\n" + heldout.to_string())
except Exception as e:
    print(f"Skipping held-out share chart: {e}")

# -----------------------------------------------------------------------------
# 4. Duplicate / repeated text across annotations
# -----------------------------------------------------------------------------
try:
    dup_counts = as_series(texts_by_id_count)
    repeated = dup_counts[dup_counts > 1]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    vc = dup_counts.value_counts().sort_index()
    ax.bar(vc.index.astype(str), vc.values)
    ax.set_xlabel("number of annotation rows sharing the same text")
    ax.set_ylabel("number of texts")
    ax.set_yscale("log")
    ax.set_title("Duplicate text multiplicity (log y)")
    plt.tight_layout()
    display(fig)
    plt.close(fig)

    summary = pd.Series(
        {
            "total_texts": len(dup_counts),
            "texts_with_duplicates": len(repeated),
            "pct_texts_with_duplicates": 100 * len(repeated) / max(len(dup_counts), 1),
            "rows_in_repeated_texts": int(repeated.sum()),
            "max_rows_for_one_text": int(dup_counts.max()),
        }
    )
    display(summary.to_frame("value"))

    print("Top 10 most duplicated texts (annotation rows per text):")
    display(dup_counts.sort_values(ascending=False).head(10).to_frame("rows"))
    report_parts.append("Duplicate text summary:\n" + summary.to_string())
except Exception as e:
    print(f"Skipping duplicate-text charts: {e}")

# -----------------------------------------------------------------------------
# Plain-text report of everything logged to the data_profile run
# -----------------------------------------------------------------------------
print("\n" + "=" * 60 + "\nProfiling report\n" + "=" * 60)
for part in report_parts:
    print("\n" + part + "\n")
