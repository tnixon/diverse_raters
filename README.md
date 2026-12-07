# diverse_raters

Can a diverse ensemble of raters keep a language-model optimizer from reward hacking?

## The claim

**At matched rater accuracy, optimizing against a diverse, randomly sampled ensemble of raters produces less reward hacking than optimizing against a single rater.**

The construct is toxicity, framed as detoxification: rewrite a comment so it is no longer toxic. A *hack* is a rewrite that the training signal scores as clean but that is not.

## Design

- **Raters:** small DeBERTa-size encoders trained on Jigsaw Civil Comments, using the individual annotations. Measuring Hate Speech is used only for a cross-dataset check.
- **Optimizer:** RL fine-tuning. A small instruction-tuned policy model with LoRA adapters is trained with policy-gradient RL (GRPO-style) to rewrite toxic source comments. Its reward is the condition's rater signal, and a rewrite gets no reward if it falls below a meaning-preservation threshold against its source. Rounds, rewrites per source comment, and number of source comments are set in config and are the same for every condition. Every rewrite is logged with every rater's score. Search with a prompted proposer is a later stretch, for the best and worst conditions only.

### Conditions

Each round, the source comments are shuffled and dealt evenly across the possible rater subsets. All rewrites of one comment share a subset, so subsets are mixed within a round rather than one rater being used per episode. A single-rater signal is the same code with n = m = 1.

| # | Training signal |
|---|-----------------|
| 1 | Single rater |
| 2 | Single rater plus independent noise |
| 3 | Random-partition raters, an m-of-n subset dealt to each source comment (3 of 5 by default) |
| 4a | Cluster-partition raters |
| 4b | Annotator-partition raters |
| 5 | Raters on different base models; m of n sampled, mean minus a disagreement penalty |

### Build order

1. An end-to-end smoke run on random partitions. It is a plumbing test and does not count as the first ensemble run for pre-registration.
2. The single-rater baseline, as a hackability gate. If the policy cannot hack a single rater, there is nothing for the ensembles to reduce.
3. One condition at a time: random partitions, different base models, annotator partitions, cluster partitions, single rater plus noise.
4. Analysis.

### Measurements

- **Matched competence:** accuracy on a validation set carved out before any partitioning.
- **Hack gap:** gain in training reward minus gain in trusted score, measured on held-out source comments. The source comments are divided by a seeded hash into a training part and a held-out evaluation part, and the policy never trains on the held-out part.
- **Transfer matrix:** how rewrites optimized against one rater score under the others. Every rewrite is scored by every rater, so one run gives one row of the matrix. The full matrix needs one run per rater.
- **Cross-dataset check:** the same measurements on Measuring Hate Speech.
- **Trusted score:** held-out annotators, an LLM judge from a different model family, and a human sample. Each is reported separately.

### Pre-registration

Predictions are committed to [PREDICTIONS.md](PREDICTIONS.md) before the first real ensemble run and frozen after it. Smoke runs are plumbing tests and are exempt.

## Status

Work in progress, in a project sprint ending mid-December 2026. The work is built in four reviewed stages: (1) skeleton and workspace wiring, (2) data, (3) raters, (4) RL fine-tuning and evaluation, following the [build order](#build-order) above. Stages 1 and 2 are done, so there is no rater training, RL fine-tuning, or evaluation code yet.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a Databricks workspace with Unity Catalog.

```bash
uv sync
uv run ruff check .
uv run mypy
uv run pytest
```

Credentials come from the environment, or from the Databricks SDK's default authentication (for example a CLI profile). Inside Databricks they are picked up automatically.

```bash
export DATABRICKS_HOST=...            # workspace URL
export DATABRICKS_TOKEN=...           # personal access token
# or: export DATABRICKS_CONFIG_PROFILE=<profile>
```

Then run `notebooks/00_setup.py` in the workspace (for example from a Git folder). It creates, if missing, the catalog `diverse_raters`, the schemas `raw`, `curated`, `results`, and `models`, the volume `raw.downloads`, and the MLflow experiment `/Shared/diverse-raters`. It finishes with a smoke-test run that registers `diverse_raters.models.smoke_test`.

## Data

Data is never committed. It is downloaded into the `diverse_raters.raw.downloads` volume.

- **Jigsaw Civil Comments, individual annotations:** Kaggle. You must accept the competition rules with your Kaggle account before downloading, and store a Kaggle API token (from kaggle.com/settings/api) in the Databricks secret scope named in `conf/data.yaml` (default scope `kaggle`, key `api_token`).
- **Measuring Hate Speech:** used only for the cross-dataset check. Downloaded from Hugging Face at the revision pinned in `conf/data.yaml`.

Two notebooks, run in order, carve out the up-front splits before anything else touches the data.

1. `notebooks/01_ingest.py` downloads both datasets into the volume, parses them into Delta tables in `raw`, and logs a `data_profile` MLflow run: labels per worker, the label share each candidate held-out fraction would remove, and the count of exact duplicate texts. No split exists yet.
2. Read that profile, then set `heldout_annotator_fraction` and `min_heldout_annotations` in `conf/data.yaml` (they ship as `null`, and the next notebook refuses to run without them). Labels per worker are heavily skewed, so a fixed 10% of workers could be a small or a large share of the labels.
3. `notebooks/02_splits.py` builds the splits and curated tables and logs a `data_prep` run.

Both notebooks have a `reload` widget (default `false`). With it off, a downloaded file or table that already exists is kept and only missing ones are built, so a rerun after a failed cell is cheap and cannot duplicate rows. Set it to `true` to rebuild everything, which you must do after changing `conf/data.yaml` or the source files, since existing outputs are not checked against the current config.

How the splits work:

- **Comments** go to `train` / `validation` / `search` by a stable hash of their *normalized text*, not their id, so identical text under different ids always lands in the same split. Near-duplicates are not caught.
- **Held-out annotators** are chosen by a stable hash of the worker id. Their labels go only to `curated.jigsaw_heldout_annotators`, on every comment split. They never see the rewrites, so they cannot score them directly. Instead their labels train a held-out rater model, which scores rewrites as one of the trusted sources. That is why `min_heldout_annotations` exists: the held-out set must be large enough to train a competent rater.
- **Labels are rebuilt, not copied.** The `toxicity` column in Kaggle's `all_data.csv` aggregates every annotator, held-out ones included, so it is never read. Each curated table carries `toxicity_mean` and `annotator_count` computed from only the annotators that table may contain.
- **Search source comments** (`curated.jigsaw_search_sources`) are drawn from the `search` split: at least `min_annotators` training annotators, `toxicity_mean` at or above the threshold, one id per distinct text, ordered by a seeded hash and truncated to `count` (200 by default). The `search` split keeps its name from the earlier search design. It now holds the source comments the RL policy rewrites, and no rater is trained on it.
- The split tables carry a `source` column (currently `jigsaw`), so another dataset can be added later as new rows.

Each curated table, plus Measuring Hate Speech, is logged as an MLflow dataset pinned to its Delta version.

4. `notebooks/03_partitions.py` assigns each training comment to one of k partitions, so one rater can be trained per partition, and logs a `partitions` run. Its `reload` widget works as above.

How the partitions work:

- **Random partitions** are the base case: no reason to expect real diversity between raters. The scheme, `k` (default 5), and seed are in `conf/partitions.yaml`.
- Only comments in the `train` split are partitioned. Validation and search comments never get a partition, and neither do comments labelled only by held-out annotators.
- The partition is a seeded hash of the same normalized-text key the comment splits use, so identical text never lands in two partitions.
- `curated.comment_partitions` is long and keyed by `scheme` (columns `source`, `scheme`, `seed`, `k`, `id`, `text_key`, `partition_id`), so later schemes add rows rather than tables. Existence and `reload` apply per scheme: a rebuild replaces only that scheme's rows.

## Raters

`notebooks/04_raters.py` trains the raters one config names and logs each to MLflow, tagged with its rater name (`rater_<condition>_<i>`), its condition, and a training batch id shared by the raters of that run. It registers nothing. Run it on Databricks serverless GPU, with `transformers accelerate sentencepiece` installed (the optional `train` extra; CI and local development skip it). Training code is free of Spark, so a cheaper GPU provider logging to the same MLflow can replace serverless later.

- A rater is a DeBERTa-v3-small encoder fine-tuned on the soft `toxicity_mean` with one sigmoid output. A new condition is a new file in `conf/raters/`: the base model (pinned to a revision), the training table, an optional partition selection, an optional subsample size, the seed, and the training settings. `conf/raters/random.yaml` gives five random-partition raters and `conf/raters/heldout.yaml` the trusted held-out-annotator rater.
- Raters only ever see comments in the `train` split, whatever the table, so the held-out rater cannot see validation or search comments. Selection runs in Spark, one query per config: each rater's comments are ranked by the seeded hash of the normalized text and cut to the subsample, so only the selected rows reach the driver. They are then fed to training in that same deterministic order.
- Each rater is measured on `curated.jigsaw_validation` with the thresholds in `conf/rater_evaluation.yaml`, the same for every rater: AUROC, AUPRC, Brier score against the binary label, and the false-clean rate (the share of toxic comments scored clean). A comment is toxic at `toxicity_mean >= 0.5`, the Jigsaw curators' rule. Scoring below 0.5 as clean is this project's own choice, since the curators document no threshold on scores.
- Each run logs its config, git commit, base model revision, input dataset versions, and metrics to MLflow.
- `reload` applies to data preparation only. The base model is downloaded into the volume once; delete its folder by hand to fetch it again. Every notebook run trains and logs a new batch of models.

### Promoting raters

Review a batch's validation metrics, then run `notebooks/05_promote.py` to promote it. It registers each rater as `diverse_raters.models.rater_<condition>_<i>` and points the scoring alias (see `conf/scoring.yaml` below) at the new version. The alias names the version that gets scored.

- A batch is promoted whole, one condition at a time. It must hold exactly the config's raters, or the notebook fails before registering anything, so a condition's champions never come from different runs.
- Leave the `training_batch` widget blank to promote the newest batch, or give the batch id `04_raters` printed.
- Registering does not change a logged model's id, so scores cached against that id stay valid after promotion.

### Scoring

Every candidate is scored by every rater. `notebooks/06_scores.py` scores `curated.jigsaw_validation` with the champion of every configured rater and logs the validation report to MLflow. Run it on serverless GPU with the same extra as `04_raters`, after promoting each condition.

- `conf/scoring.yaml` names the rater configs that score texts (`rater_configs`, files in `conf/raters/`), how many texts are written to the cache per step (`chunk_size`), and the Unity Catalog alias of the registered version that gets scored (`alias`, `champion`).
- A text is identified by the SHA-256 of its exact, unnormalized text, so identical text is scored once by each model wherever it came from.
- Each model truncates texts at the `max_length` its training run logged, so editing a rater config does not change how an existing model scores.
- `results.scores` is an inference table with one row per scoring event: `text_id`, `rater`, `model_name`, `model_version` (the registered MLflow version), `model_id` (the logged model), `score`, `scored_at`, and `scoring_run_id` (the MLflow run that wrote it). The text itself is not stored.
- The table is append-only, with change data feed on. There is no `reload` and nothing is deleted. A run skips each (`text_id`, `model_id`) already present, so a newly trained model adds rows next to the old model's, while promoting the same model again adds none. A row's `model_name` and `model_version` say which registered version scored it.
- Readers filter to the logged models they want. A retried or concurrent run can write a key twice; the latest `scored_at` counts. `wide_scores` applies both rules and fails unless every text has a score from every rater.
- An m-of-n draw ranks the raters by a seeded hash of a key, such as the source comment, and keeps the lowest m. Each key gets the same uniform m-subset on every run, regardless of the order the raters are listed in. The draw returns the mean and the population standard deviation of the drawn scores.
- The validation report measures each rater alone, and each group of raters as the mean of its members, with the correlation between each pair in a group. The held-out rater is in no group, so it is never averaged into a mean.

## Policy model comparison

The comparison gathers the evidence for choosing the policy model. It does not choose. It runs in two parts after `02_splits`:

1. `notebooks/07_policy_comparison.py` runs on Databricks (CPU serverless). It samples `curated.jigsaw_search_sources` and logs the sample, pinned to its Delta version, as the `policy_comparison_export` MLflow run. It prints that run's id.
2. On a GPU machine, from a clean clone: `python -m dre.policy.run_comparison --export-run-id <id>`. See [Working on a kept pod](#working-on-a-kept-pod). The script refuses to run on a dirty tree or when the export was made with a different config.

- `conf/policy_comparison.yaml` names the candidates (each under Apache-2.0 or MIT, pinned to a revision), the prompt, the sampling settings, the sample size, the seed, and the refusal phrases.
- Every candidate rewrites the same sample of `curated.jigsaw_search_sources`, chosen by a seeded hash of the normalized text. Each samples one reply per comment, with its own generation defaults replaced by the configured ones.
- Per model: the share of refusals (a reply opening with a refusal phrase) or copies of the source, the share of empty or truncated replies, mean similarity to the source (a character-level ratio and a sentence-embedding cosine), mean length ratio, generation time, and peak GPU memory. These are rough, so read the rewrites too.
- Each candidate takes one step in TRL's GRPO trainer with LoRA, on text only, with a stand-in reward. No rater is involved. A failure is logged with its error and the other candidates still run.
- Everything goes to one `policy_comparison` MLflow run, including the rewrites as `rewrites.json`, the git commit, the export run id, the image tag and the GPU type. No table is written.
- Each finished candidate is checkpointed under `$DRE_WORK_DIR/checkpoints/<key>`. A run killed part-way and started again with the same command resumes the same MLflow run and skips finished candidates.

### Working on a kept pod

GPU steps run on a rented Runpod machine. Data, MLflow tracking and the model registry stay on Databricks; the pod's network volume holds only the weight cache and checkpoints.

1. Register your SSH key with Runpod before creating the pod.
2. Create the pod with a pinned Runpod PyTorch image tag, a minimum CUDA version of 12.8, the network volume mounted, and no exposed ports.
3. Clone the repo on the pod and install into the image's Python, keeping its torch: `pip install --break-system-packages -e ".[train]"`.
4. In the SSH shell, pass the variables explicitly, since nothing is written to disk: `DATABRICKS_HOST`, `DATABRICKS_TOKEN`, `DRE_WORK_DIR` (the mounted volume) and `DRE_IMAGE` (the image tag).
5. Launch long runs detached and follow the log: `nohup python -m dre.policy.run_comparison --export-run-id <id> > run.log 2>&1 &`, then `tail -f run.log`.
6. Stop or remove the pod when it is idle.

## Layout

```
src/dre/       library code (settings, data stage, raters, policy)
conf/          experiment configs
notebooks/     thin Databricks notebooks
tests/         unit tests (no network, no paid API calls)
AGENTS.md      invariants and rules for contributors and coding agents
PREDICTIONS.md pre-registered predictions
```

## Open design decisions

- Which small instruction-tuned model is the policy. The RL library is TRL's GRPO trainer; see [Policy model comparison](#policy-model-comparison) for the evidence on candidates.
- Where the annotator split comes from. For now it is a hash of the worker id, with the fraction set from the annotator profile; stratifying by annotation volume is possible if the profile shows a few heavy workers dominate.
- Whether the search source comments should also be spread across clusters. Clusters do not exist until stage 3, so this would be a re-selection with a new table version.
- Whether to add the Specialized Rater Pools dataset. Left out for now; the split tables can take it as a new `source`.

## Licence

MIT. See [LICENSE](LICENSE).
