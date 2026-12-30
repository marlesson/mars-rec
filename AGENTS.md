# AGENTS.md — Guide for AI Agents

This document guides AI agents (Claude Code, Copilot, Cursor, etc.) on how to navigate, modify, and extend the MARS-Rec project.

## Language standard

**All documentation, code comments, commit messages, and PR descriptions in this project MUST be written in English.** This is an international project and English is the standard language across all artifacts.

## Work in a git worktree (mandatory)

**Every task that modifies files MUST be done in a dedicated git worktree, never directly in the main checkout.** The main checkout may hold someone else's in-progress work (or another agent's); a worktree isolates each task on its own branch.

1. Create the worktree under `.claude/worktrees/` (gitignored), branching from an up-to-date `main` and using the branch prefixes from `CONTRIBUTING.md`:
   ```bash
   git fetch origin main
   git worktree add .claude/worktrees/<short-name> -b <type>/<short-name> origin/main
   cd .claude/worktrees/<short-name>
   ```
   Claude Code agents can use the built-in `EnterWorktree` tool instead, which does the same thing.
2. Run every command (edits, `make lint`, `make test`, git) from inside the worktree. Do not `cd` back to the main checkout to work.
3. **Set `PYTHONPATH=src:.`** for anything that imports `mars_rec`. The shared `.venv` has an *editable install pointing at the main checkout's `src/`*, so without it Python silently loads the main checkout's code, not the worktree's:
   ```bash
   PYTHONPATH=src:. make test
   PYTHONPATH=src:. python -c "import mars_rec; print(mars_rec.__file__)"  # must print a path inside the worktree
   ```
4. Training outputs default to `output/` relative to the current directory, so runs started in a worktree stay in that worktree. Set `OUTPUT_PATH` explicitly to reuse cached datasets/runs from the main checkout.
5. Do not use bare `git stash` / `git stash pop`: the stash stack is shared across all worktrees. Use a temporary WIP commit instead.
6. When the branch is merged (or abandoned), remove the worktree: `git worktree remove .claude/worktrees/<short-name>` and delete the branch.

Read-only tasks (answering questions, reviewing code, exploring) do not need a worktree.

## Project overview

MARS-Rec is a framework for training deep learning models for recommendation systems. It uses Luigi for pipeline orchestration, PyTorch for models, and PyTorch Lightning for the training loop. It contains no Reinforcement Learning, bandits, or exploration policy code.

**Scope rule**: this repository holds only the framework (`src/mars_rec/`) and the reference projects under `examples/`. Application / competition / research code (custom models, sweeps, submission pipelines) does not belong here — keep it in a separate project that depends on `mars-rec` as a library. Framework code must stay domain-agnostic: no hard-coded column names, dataset names or competition-specific logic in `src/`.

## Directory structure

```
src/mars_rec/          # Framework source code (the only installable package)
  meta_config.py            # ProjectConfig, Column, IOType — central definitions
  cli.py                    # CLI (Click): "run supervised", "run data", "task-id", "sweep", "list", "results", "compare", "predict", "evaluate", "export", "visualize"
  run_config.py             # Run files (.toml/.yaml/.json) → validated task params / Luigi config section (`run supervised --config`); `${run:file}` references to other runs
  filtering.py              # CandidateProvider / CandidateFilter — inference-time candidate pools
  inference.py              # Standalone inference + evaluation (run_inference, run_evaluate)
  export.py                 # export_model — torch.export / TorchScript / ONNX + export.json manifest (`mars-rec export`)
  selection.py              # Constrained epoch selection: monitor_constraint parsing, constrained score, select_epoch
  sweep.py                  # `mars-rec sweep`: grid / one-at-a-time expansion, sequential runner, ranking on validation
  tradeoff.py               # Trade-off reporting across runs (`results --pareto/--budget`): Pareto front, budget selection on val
  evaluation.py             # Offline ranking evaluation: queries, full-catalog ranking, metrics, popularity baseline, paired bootstrap CIs
  reranking.py              # Reranker interface (stateless / stateful stream replay / batch), MMR, exposure controller
  visualization.py          # Architecture visualization — single module, SVG-only.
                            # Exposes generate_architecture_diagram(), trace_model_shapes(),
                            # extract_model_ir(), render_svg_flow(), load_model_from_task(),
                            # print_text_summary(). No external system deps.
  luigi.cfg                 # Default Luigi configuration
  data/
    dataset.py              # PyTorch Datasets: InteractionsDataset, InteractionsWithNegativeSamplingDataset (the shared negative loop) + one shortcut class per sampler
    negative_sampling.py    # NegativeSampler strategies (uniform, popularity, DNS, FairNeg, ..., MixtureNegativeSampler): only *which item* fills a negative slot. Hooks: set_model (DNS), set_epoch, observe (training feedback, `wants_feedback`), required_columns
    candidate_features.py   # Per-candidate feature rewrite (lookup + hook), shared by samplers/eval/inference
    task.py                 # BasePrepareDataFrames — Luigi task for train/val/test split (split_strategy: global / column / per_user_ratio / per_user_time / date)
    utils.py                # DownloadDataset helper
  model/
    abstract.py             # RecommenderModule — base class for ALL models
    base_model.py           # LogisticRegression — baseline model
    contract.py             # validate_model_contract — fail-fast forward()/shape/loss checks before training
  simulation/
    training.py             # SupervisedModelTraining + run_evaluate — MAIN FILE (~2.4k lines)
  torch/
    callbacks.py            # Lightning callbacks
    data.py                 # Custom DataLoader and BatchSampler
    init.py                 # Weight initializers
    lightning_module.py     # RecommenderLightningModule (Lightning wrapper)
    loss.py                 # Custom loss functions
    metrics.py              # Evaluation metrics (METRIC_REGISTRY)
    optimizer.py            # RAdam optimizer
    summary.py              # Model summary print
  utils/
    files.py                # Output artifact path functions (OUTPUT_PATH env var supported)
    index_mapping.py        # Categorical → integer mapping for embeddings
    logging.py              # Logger setup (root handler on stderr: stdout is only command output, e.g. `task-id --json`)
    reflection.py           # load_attr — dynamic module import by string
    utils.py                # General utilities (parallel literal_eval, reduce memory)
    download.py             # download_file — stdlib HTTP download (certifi CA bundle, atomic rename)
    serialization.py        # Safe loading of weights.ckpt / index_mapping.pkl (no code execution)
    checkpoint_sync.py      # Mirror / restore a --resume run to MARS_REC_CHECKPOINT_URI (gs:// or a directory)
    plot.py                 # Training / evaluation figures (history, scores, ranking vs popularity, CM/ROC/PR)
    style.py                # Shared visual tokens (palette, ink, fonts) for plot.py and visualization.py

examples/                   # Reference recsys projects (public datasets auto-download; synthetic is offline)
  synthetic/                # Generated offline — matrix factorisation; backs tests/test_examples_e2e.py
  movielens/                # MovieLens 1M — NCF (collaborative filtering + side features)
  lastfm/                   # Last.fm HetRec 2K — sequential SASRec-lite (bce_logits, sampled negatives)
  lastfm_next_item/         # Last.fm HetRec 2K — SASRec with full-softmax CE ([batch, n_items], predict)
  online_retail/            # UCI Online Retail — session-based GRU4Rec (session_id as user)
  amazon_beauty/            # Amazon Beauty 5-core — content-based two-tower (text emb)
  movielens100k_slate/      # MovieLens 100K — slate ranking (available_items + metadata)
  movielens100k_retrieval/  # MovieLens 100K — two-tower retrieval with InfoNCE (get_target_emb)

docs/                       # Documentation site (MkDocs Material) — published to GitHub Pages
  _ext/griffe_sphinx_roles.py  # Docs-only griffe extension: Sphinx roles → Markdown links
  reference/api/*.md        # mkdocstrings stubs (`::: mars_rec.<module>`) — API pages are generated
mkdocs.yml                  # Site config + nav (strict build)

scripts/
  make_vertex_config.py     # Builds the Vertex AI job config used by `make vertex-run`
  make_regression_fixtures.py  # Regenerates tests/_fixtures/{legacy_artifacts,golden_history.json}

tests/                      # Pytest suite (test_dataset, test_loss, test_metrics, test_meta_config, ...)
CONTRIBUTING.md             # Branch / lint / PR workflow
.github/                    # CI + Docs + Release (PyPI, on v* tags) workflows, Dependabot, PR template
Makefile                    # Development / Docker / Vertex AI targets (`make lint` = ruff check + format --check)
Dockerfile                  # CPU/GPU image (default base: pytorch/pytorch:2.14.1-cuda12.6)
entrypoint.sh               # Container entrypoint (dataset download, checkpoint URI for --resume, Vertex AI artifact upload; tested in tests/test_entrypoint.py)
pyproject.toml              # Package metadata + dependencies; requirements.lock pins them
```

## Execution flow

The pipeline follows this sequence orchestrated by Luigi:

```
1. DataTask (e.g., GenerateSyntheticData)
   └── Generates or downloads raw data
       │
2. BasePrepareDataFrames (e.g., PrepareSyntheticDataFrame)
   └── Reads CSV → filters → splits train/val/test → saves 3 CSVs
       │
3. SupervisedModelTraining
   ├── Loads train/val/test DataFrames
   ├── Creates index_mapping (categorical → integer)
   ├── Instantiates the model (RecommenderModule) within RecommenderLightningModule
   ├── Trains with PyTorch Lightning (callbacks: EarlyStopping, Checkpoint, CSVLogger, TensorBoard if the `tensorboard` extra is installed)
   ├── Evaluates on the validation set
   ├── Generates predictions on the test set
   ├── Optional (ranking_metrics=True): full-catalog ranking evaluation (evaluation.py) → ranking_metrics,
   │   ranking_baseline, ranking_protocol + ROC-AUC in metadata.json
   └── Saves artifacts: params.json + metadata.json at the root, model/ (weights.ckpt, index_mapping.pkl, …),
       training/ (history.csv, plots, samples) and eval/test/ (metrics.json, predictions.csv, per_query.parquet, plots/)
```

After training, two standalone entry points reuse the same artifacts:

- **`run_inference`** (`inference.py`) — top-k predictions from a `params.json` + `weights.ckpt` + `index_mapping.pkl`, exposed as `mars-rec predict`.
- **`run_evaluate`** (`simulation/training.py`) — re-runs evaluation on the original test split or on an external CSV/parquet, exposed as `mars-rec evaluate`.

## Key concepts the agent MUST understand

### 1. ProjectConfig is the central contract

All configuration for a recommendation project lives in `ProjectConfig`. It defines:
- Which columns exist and their types (`IOType`)
- Which task prepares the data
- Which dataset class to use

**Location**: `src/mars_rec/meta_config.py`

When creating a new project, ALWAYS start with the `ProjectConfig`.

### 2. Dynamic class resolution by string

The framework uses strings to reference classes (via `load_attr` in `utils/reflection.py`):

```python
# Example: "examples.movielens.model.MovieLensNCF"
# Is resolved to the MovieLensNCF class at runtime
```

This means `project` and `recommender_module_class` are **importable Python paths** (dotted notation). The `PYTHONPATH` must include the project root directory.

### 3. forward() argument order

The model's `forward()` method receives tensors in the **same order** as the columns defined in `ProjectConfig.input_columns`:

```python
# If ProjectConfig has:
#   user_column = Column("user_id", IOType.INDEXABLE)
#   item_column = Column("item_id", IOType.INDEXABLE)
#   other_input_columns = [Column("price", IOType.NUMBER)]
# Then forward receives:
def forward(self, user_ids, item_ids, price):
```

### 4. forward() output shape

The expected `forward()` output depends on the loss function:

| Loss | Output shape | Notes |
|---|---|---|
| `bce`, `implicit_feedback_bce` | `[batch_size]` | Probabilities (apply `sigmoid` in the model) |
| `bce_logits`, `bce_logits_smooth`, `focal_loss` | `[batch_size]` | Raw logits (in `_LOGIT_LOSSES`; metrics get `sigmoid(score)`) |
| `bpr`, `ranknet`, `lambdarank` | `[batch_size]` | Raw logits; pairwise/listwise. Per-user only with `negative_pairing="paired"` (each positive followed by its own negatives, whole-group batches via `FasterBatchSampler(group_size=)`, the loss's `group_size` set by training); the default `random` layout pairs across users |
| `mse` | `[batch_size]` | One score per row |
| `dummy` | scores `[batch_size]` in `eval()` | Self-loss model: `compute_loss(inputs, targets)` is the train **and** val loss (val seeded per batch from `seed`, RNG-restored). Without the hook `val_loss` is not logged and `monitor_metric=val_loss` raises `ModelContractError` |
| `ce`, `nll` | `[batch_size, n_items]` | Scores over the item vocabulary (next-item / sequence models) |
| `infonce`, `cosine_similarity`, `hardneg_infonce` | embeddings | `EmbeddingRecommenderLightningModule` |

The user-facing version of this table lives in `docs/concepts/models.md` — keep both in sync.

For `[batch_size, 1]` outputs, add `.squeeze(-1)`:

```python
def forward(self, user_ids, item_ids):
    ...
    return torch.sigmoid(score).squeeze(-1)  # [batch, 1] → [batch]
```

Point-wise models can implement the optional factorised scoring protocol, `encode_query(*inputs)` plus `score_matrix(query, items) -> [B, n_items]` (`model/abstract.py::has_factorized_scoring`; reference: `examples/synthetic/model.py`). Full-catalogue ranking (test evaluation, `val_<ranking metric>` per epoch, `mars-rec predict`) then goes through `inference.score_candidates_factorized` instead of expanding `n_queries × n_items` rows. Dispatch: `SupervisedModelTraining._use_factorized_scoring`. It falls back when the project has `candidate_feature_lookup`/`candidate_feature_fn` or `ranking_scoring="expand"` (ID-neutral at `auto`). `contract.py::check_factorized_scoring` checks the scores equal `forward()` with the item swapped.

For CE-based next-item prediction, return logits without squeezing:

```python
def forward(self, *features):
    ...
    return self.head(hidden)  # [batch, n_items]
```

Mismatched shapes are the most common source of `RuntimeError: target size != input size`. `SupervisedModelTraining.validate_model` (`model/contract.py`) now catches them before training: it checks the `forward()` signature against the batch, runs a forward pass and a dry training step on 8 training rows, and checks the output shape for `bce*`/`mse`/`implicit_feedback_bce` (exactly `[batch]`), `ce`/`nll` (`[batch, C]`, `C` > every target index) and `focal_loss`. It raises `ModelContractError` with the column names and batch shapes. It runs in `eval()` under `no_grad` and restores every RNG, so training is bit-identical with or without it. Split CSVs missing a declared column fail with the missing and available column names.

Epoch selection: `monitor_metric` defaults to `val_loss`. A `val_<ranking metric>` value (e.g. `val_ndcg@10`, with `monitor_mode=max`, enforced for accuracy metrics) adds `torch/callbacks.py::RankingValidationCallback`, which ranks `val_ranking_sample_size` validation queries every epoch through `SupervisedModelTraining._validation_ranking_metrics` (same `evaluation.py` protocol and `_rank_frame` helpers as the test evaluation, seen items = train only), RNG-neutral, and logs `val_<name>`. The same callback runs when `ranking_item_group_column` is set (the item groups are passed to the validation ranking, so `val_<group exposure metric>` is in `history.csv` every epoch) or when `monitor_constraint` names a ranking metric. Group metrics can be monitored (direction enforced: `evaluation.py::group_metric_direction`). `monitor_constraint="val_x<=c,..."` (ID-neutral when empty, parsed by `selection.py`) adds `torch/callbacks.py::ConstrainedSelectionCallback`, which writes `selection.constrained_score` to `trainer.callback_metrics["val_constrained_score"]` at `on_validation_end` (before `EarlyStopping`; `ModelCheckpoint` runs last); checkpoint and early stopping monitor that key, and `metadata.json` / `plot_history` / `results` use `selection.select_epoch` with the same rule.

### 5. Index mapping

Columns of type `IOType.INDEXABLE` are converted from categorical values to integers before being passed to the model. The mapping is automatically created by `SupervisedModelTraining` and saved to `index_mapping.pkl`.

- Index `0` is reserved for unknown values (never seen during training)
- Index `1` is reserved for `None` / `NaN`
- Index `2` is reserved for `-1` / `"-1"` (the pad token for sequence columns)
- Actual values start at `3`

Inference never returns a reserved slot as a recommendation: `build_reverse_item_mapping` drops them and `predict_top_k` masks their logits.

### 6. Luigi caching and --no-cache

Luigi marks tasks as DONE based on the existence of output files. For `SupervisedModelTraining` the output is the `<task_id>/_SUCCESS` marker, written as the very last step of `run()`, so a run killed midway is re-executed instead of being treated as done. Use `task.task_dir` (not `task.output().path`) for the run directory. With `resume=True` (`--resume`, `significant=False`, so not in the task id) a second `ModelCheckpoint` writes `model/last.ckpt` every epoch, a failed run keeps its directory, the next attempt calls `trainer.fit(ckpt_path=last.ckpt)` and re-adds the pre-crash `metrics.csv` rows (the CSVLogger deletes the file), and `last.ckpt` is removed after `_SUCCESS`. Not `save_last=True` on the monitored checkpoint: Lightning only refreshes "last" when a top-k checkpoint is saved. On Vertex the run dir is local, so it does not survive Spot preemption. Legacy flat-layout runs without the marker count as done when they have a checkpoint and `metadata.json` (`utils/files.py::is_complete_run`). To force re-execution of a finished run:

- Use `--no-cache` in the CLI: `mars-rec run supervised --no-cache ...`
- Manually delete the output directory, OR
- Change a task parameter (generates a new task_id hash)

`--no-cache` works by calling `task.invalidate_cache()` which deletes the data preparation and training outputs before starting Luigi, forcing re-execution of the entire pipeline.

### 7. CLI commands

The CLI exposes eleven commands rooted at `mars-rec`:

| Command | Purpose |
|---|---|
| `run supervised [--no-cache] [--config run.toml] [--seeds 1,2,3]` | Full training pipeline (data prep + train + eval). `--no-cache` calls `task.invalidate_cache()` to force re-execution. `--seeds` runs one run per seed (sequential, stops at the first failure; not combinable with `--seed`). `--config` reads the parameters from a run file (`run_config.py`): it is validated against the task (unknown keys and bad values fail with the parameter name), written as the task's section of a temporary Luigi config, and command-line flags override it. Same `task_id` as the equivalent flags. A `${run:other.toml[?seed=42]}` value in `recommender_extra_params` references another run: `run_config.resolve_run_references` resolves it per seed (this run's seed unless pinned) to the placeholder `run-ref://<key>` plus `run_references` (task family, id, significant params; ID-neutral when empty), the referenced run becomes a Luigi dependency (`TorchModelTraining._requires`, `input()` unchanged; rebuilt with every parameter explicit by `run_config.build_task`, so the dependent's Luigi section never leaks into it) and the model gets its directory under the current `OUTPUT_PATH` (`resolve_run_placeholders`, also in inference/visualization). |
| `task-id [--config run.toml] [--json] [flags]` | Print the `task_id` `run supervised` would use for the same `--task-class` / `--config` / flags, without running anything (`cli.py::_build_task`, Luigi's own command-line parser, also used by `--no-cache`). `--json` adds `task_dir` and `complete` (`_SUCCESS`). |
| `run data <module> <Task>` | Run an arbitrary Luigi task (e.g. just the data preparation). |
| `list [--project] [--limit]` | List executed runs (date, project, model, epochs, task_id). |
| `sweep --config base.toml --grid sweep.toml [--mode grid\|one-at-a-time] [--seeds] [--select val_m:max] [--constraint …] [--keep-going] [--dry-run] [--name]` | Sequential tuning (`sweep.py`): grid / one-at-a-time expansion of a base run file (dotted `recommender_extra_params.<k>` keys), each run trained like `run supervised --config` (`cli._train_sweep_run`, same task ids; `_SUCCESS` runs reused), stops at the first failure unless `--keep-going`. Ranks configurations by the kept epoch's validation metric (seed means, `selection.constrained_score` with `--constraint`) and writes `OUTPUT_PATH/sweeps/<sweep_id>/{sweep.json,sweep.csv}`. |
| `results [--project] [--metric] [--sort-by] [--params] [--limit] [--group-seeds] [--sweep ID] [--pareto …\|--budget …]` | Compare metrics across runs; reads `params.json` + `history.csv` + `metadata.json`. Epoch metrics (including `val_<ranking metric>` columns when training monitored one) are those of the best epoch (`metadata.json` `history.best_metrics`, else `monitor_metric`/`monitor_mode` over `history.csv`), not the last. `--group-seeds` merges runs whose params differ only in `seed` into `mean ± std` rows with `n_seeds`; the key is `run_config.configuration_key` (also the trade-off `_config`): ID-neutral parameters missing or at their default are dropped, and `run_references` keep family + params without `task_id` and without the base's `seed` unless pinned (`pinned` is recorded only when a query string pins something, so unpinned references keep their task ids; legacy records: seed ≠ run seed ⇒ pinned). Trade-off mode (`tradeoff.py`): `--budget 'm<=a,b' --objective m:max` / `--pareto m1:max,m2:min [--plot]`, chosen on `--select-on val` (kept epoch's `val_<m>`, else `eval/val`), reported on test, one selection per `--group-by` (params key or `re:<pattern>`); infeasible budgets print `—`. `--sweep ID` keeps only the runs of a sweep (`sweep.json`), before any trade-off report. `--include-rerank-grids [NAME]` adds every reranker-grid configuration (`eval/<grid>/rerank/summary.csv`, `tradeoff.grid_rows`, identity skipped) grouped as `<run group>/<grid family>`, or by family alone with `--grid-group family` (method leaderboard, `tradeoff.grid_rows(group_by_family=True)`); `--family-map 'regex=label,...'` renames groups (`tradeoff.parse_family_map` / `map_groups`, first full match wins, unmatched patterns warned); `Chosen runs` adds the rank by test objective and the candidate's `base` / `config`. `--include-identity` (#102) makes a run with a grid `identity` row a candidate through that row instead of its run row (`grid_rows(include_identity=True)`: group = run group, `source="identity"`; one per grid; `frame.attrs["replaced_runs"]`; mixed seeds warn and stay unmerged). |
| `compare --task-ids A,B[,C] [--metric ndcg@10 ...] [--test bootstrap\|permutation] [--by user\|query] [--holm] [--intersect]` | Paired significance tests between runs on the same test queries: reads `eval/<eval>/per_query.parquet` (written by the test evaluation), refuses runs with different query sets / ground truth unless `--intersect`, averages per user, prints mean difference (B − A), paired bootstrap CI and p-value per pair; `--holm` adjusts. Implemented in `stats.py` (numpy only, seeded). `--task-ids <one run> --grid <name> --configs a,b [--grid-split test]` compares configurations of a reranker grid. `--units <task_id>[:<grid>/<config>],...` mixes runs and grid configurations of different runs (`cli._load_unit`). Seed pooling (#94): a `;`-joined unit group (one unit per seed, paired by position, `cli._check_group_seeds` warns on seed mismatches) or `--group-seeds` (`cli._seed_groups`: every run → finished runs with the same `configuration_key`, paired by seed, unshared seeds dropped) → `cli._pooled_values` averages each user's (query's) values over the seeds and one `stats` test runs on them; output adds `n_seeds` / `per_seed_difference`. Matched mode (#95): `--target <unit> --against <run>:<grid>[/<family>] --match 'm<=target' --objective m:max [--select-on val]` (`cli._compare_matched`): per family, `tradeoff.matched_selection` picks the best val objective among grid configurations meeting the clauses (`tradeoff.parse_match`) against the target's value (`cli._target_values`: own grid config, else the `identity` row of its same-named grid, else `eval/val`, else kept epoch; non-grid sources warn), then the pair is tested on test (`cli._paired_rows`, A = baseline); infeasible families are reported; `--group-seeds` chooses per seed and pools. |
| `predict --task-id … --data … [--top-k] [--device] [--reranker …]` | Standalone batch inference → `result.json` with top-k items per user. Implemented in `inference.run_inference`. `--reranker` re-ranks the top `--rerank-depth` items per row. |
| `evaluate --task-id … [--data] [--name] [--metric] [--ranking-metrics] [--split]` | Re-run evaluation on original splits (Flow 1) or on an external CSV/parquet (Flow 2). Implemented in `simulation.training.run_evaluate`. Each evaluation writes to `eval/<name>/` (`test` for Flow 1, the `--data` file stem for Flow 2); only `eval/test` refreshes `metadata.json`, which is what `list/results` read. `--reranker module.Class [--reranker-params JSON] [--rerank-depth] [--rerank-block-size]` evaluates a `reranking.Reranker` applied to the model's top candidates (default name `rerank-<Class>`, `test` refused). `--reranker-grid grid.toml [--select 'metric:max'] [--constraint …]` runs `simulation.training.run_rerank_grid`: one scoring pass per split, a fresh reranker per configuration (`reranking.expand_reranker_grid`, identity first), `eval/<name or rerank-grid>/rerank/{summary.csv,selection.csv,<split>/<config>/}`; selection per family on val (`reranking.select_configurations`, `selection.constrained_score`). |
| `export --task-id … [--format {pt2,torchscript,onnx}] [--data] [--output]` | Export `forward` with a dynamic batch dim (`export.py::export_model`), reload it and check it against the model on two batch sizes, and write `export.json` (inputs/output contract). Example inputs: the run's validation split (real array/metadata shapes), else `--data`, else a synthetic batch for scalar-only inputs. ONNX needs `onnx` + `onnxscript` (not dependencies). Index mapping stays outside the export. |
| `visualize --task-id … [--mode {svg,summary}] [--trace/--no-trace] [--output]` | Generate the architecture diagram. `svg` (default) writes a hand-rolled SVG flow diagram with role colors + feature pills + tensor shapes. `summary` prints a text table. `--trace` (default on) runs a forward pass to capture real tensor shapes via hooks, on rows of the run's validation split when its dataset is available (`export.example_inputs`), else on a synthetic batch. The legacy `block`/`torchviz` modes and the `--format` flag were removed in the visualization refactor — every training run now emits `architecture.svg` next to the checkpoint automatically. |

`evaluate`, `predict`, `export`, `visualize` and `compare` (`--task-ids` / `--units`) accept `run:<file>[?param=value&...]` instead of a task id (`run_config.resolve_run_spec`, same resolution as `task-id --config <file>` + the query string as flags, path relative to the CWD; `cli._task_dir_arg` / `_resolve_run_spec` refuse a run without `_SUCCESS`; `cli._split_unit` finds a `:<grid>/<config>` suffix after the run file).

All `list/results` lookups read `output/models/SupervisedModelTraining/results/<task_id>/`. The layout inside a task directory (`model/`, `training/`, `eval/<name>/`) is defined only in `utils/files.py` — build artifact paths with its helpers, never by joining file names; old flat-layout runs are still readable through the same helpers.

## Patterns for common modifications

### Adding a new model

1. Create a file at `examples/my_project/model.py`
2. Inherit from `RecommenderModule`
3. Implement `__init__(self, project_config, index_mapping, **kwargs)` and `forward()`
4. `forward()` must return shape `[batch_size]` (`[batch_size, n_items]` for `ce` / `nll`)
5. Pass extra params via `recommender_extra_params`

### Adding a new dataset

1. Create `examples/my_project/data.py` with a class inheriting `BasePrepareDataFrames`
2. Implement: `requires()`, `dataset_dir`, `read_data_frame_path`
3. Optional: `timestamp_property`, `metadata_data_frame_path`, `transform_data_frame()`
4. Create `examples/my_project/config.py` with a `ProjectConfig`

### Adding a new loss function

1. Add the class to `src/mars_rec/torch/loss.py`
2. Register it in the `TORCH_LOSS_FUNCTIONS` dictionary in `simulation/training.py`
3. The loss must accept `(input, target)` and return a scalar

### Adding a new metric

1. Add the function to `src/mars_rec/torch/metrics.py`
2. Register it in `METRIC_REGISTRY` (same file) — the registry key is the name used in the `metrics` list

These are per-batch training / validation metrics. Offline top-k ranking metrics (computed after
training) live in `src/mars_rec/evaluation.py::compute_ranking_metrics` (cut-offs: the ID-neutral `ranking_ks` / `ranking_exposure_k` training parameters, `TorchModelTraining.eval_ks` everywhere instead of `evaluation.DEFAULT_KS`; `run_evaluate` / `run_rerank_grid` / `mars-rec evaluate --ks --exposure-k` override them per evaluation via `set_evaluation_cutoffs`; a monitored / constrained `val_<m>@k` outside them fails in `__init__`; item-group exposure fairness: `compute_group_exposure_metrics` + `ItemGroups`, enabled by the ID-neutral `ranking_item_group_column` / `ranking_group_target` / `ranking_group_position_weight` parameters, plotted to `eval/test/plots/group_exposure.png` and kept out of `ranking_metrics.png` via `is_group_metric`); add them there, with a
hand-computed test in `tests/test_evaluation.py`, and list them in `ranking_metric_names`.

### Adding a training parameter

A new significant Luigi parameter changes the `task_id` (the cache key) of **every** existing run, because
Luigi hashes all significant parameters, defaults included. To avoid that, add its name to
`TorchModelTraining._ID_NEUTRAL_AT_DEFAULT` (a class attribute: project subclasses that add parameters extend it the same way). `TorchModelTraining.to_str_params` then leaves it out
of the task id while it is at its default, so old runs keep their id and only non-default values create
new runs. `tests/test_training_flags.py` pins task ids from 0.2.0. A parameter that does not change the
trained model (like `resume`) uses `significant=False` instead. `BasePrepareDataFrames` has its own `_ID_NEUTRAL_AT_DEFAULT` (the split-strategy
parameters); both use `utils/task_params.py::drop_id_neutral_defaults`. The training task forwards a
split parameter to the data task only when it differs from its default, so the data task id (and the
split CSV names) of existing configurations do not change either.

### Adding a new optimizer

1. Add it to `src/mars_rec/torch/optimizer.py`
2. Register it in the `TORCH_OPTIMIZERS` dictionary in `simulation/training.py`

### Adding a sequence model (next-item prediction)

1. Inherit from `RecommenderModule`; accept `*features` in `forward()` (positional unpacking of `ProjectConfig.input_columns`).
2. Declare the history as an `IOType.INDEXABLE_ARRAY` column with `same_index_as` the item column (see `examples/lastfm/`).
3. Return logits over the item vocabulary: `[batch_size, n_items]` and train with `--loss-function ce`. Set `item_is_input=False`, make `output_column` the item column (`IOType.INDEXABLE`) and use `InteractionsDataset` (see `examples/lastfm_next_item/`).

### Adding an embedding (retrieval) model

1. `forward(*inputs)` returns the L2-normalised query embedding `[batch_size, dim]`; add `get_target_emb(item_ids)` returning L2-normalised item embeddings.
2. Train with an embedding loss (`infonce`, `cosine_similarity`, `hardneg_infonce`), which selects `EmbeddingRecommenderLightningModule`.
3. Same `ProjectConfig` contract as CE: `item_is_input=False`, `output_column` = item column, `InteractionsDataset` (see `examples/movielens100k_retrieval/`).

### Modifying the inference / evaluate pipeline

- `inference.py::run_inference` is the source of truth for batch top-k prediction. It loads `params.json` + `weights.ckpt` + `index_mapping.pkl`, preprocesses the input the same way training does, and writes `{top_k, k, user, time}` to JSON. The deprecated `top10s` copy was removed in 0.3.0: `--no-legacy-top10s` / `legacy_top10s=False` are accepted and ignored, `--legacy-top10s` / `legacy_top10s=True` fail.
- `simulation/training.py::run_evaluate` re-builds a `SupervisedModelTraining` instance from `params.json`, points it to the existing task dir (`task._source_task_dir`), and runs the same `evaluate()` method as the original training. Two flows: original splits (`data_path=None`) or external dataset.
- Rerankers (`reranking.py`) plug into `evaluation.py::evaluate_rankings(reranker=…)`: the pool is the plain ranking's top `rerank_depth` (same tie-break, so `IdentityReranker` reproduces the metrics exactly), replay order / blocks / `reset` / `observe` live in `reranking.rerank_queries`. Item attributes come from the split CSVs + metadata CSV (`SupervisedModelTraining._read_item_values`, first non-null wins, shared with `_ranking_item_groups`); group-aware rerankers parse groups with `evaluation.ItemGroups.from_values` (same labels / multi-label membership / catalog target as the exposure metrics). `RerankContext` carries the evaluation's `exposure_k` (`TorchModelTraining.exposure_k`: `ranking_exposure_k`, else the smallest of `eval_ks` ≥ 10, else the largest) and `position_weight`; `ExposureControllerReranker(exposure_k="eval", position_weight="eval")` tracks exactly what `exposure_tv@k` measures (defaults keep the legacy all-served / DCG state). Opt-in run access (#87): `RerankContext.task_dir` (always), `context.model` (`needs_model`), `RerankQuery.inputs` (`needs_inputs`, rows of an `InteractionsDataset` over the evaluated query rows via `inference.query_input_fn`) and `context.reference_group_shares` (`needs_validation_reference`: plain **val** ranking's `group_share_<g>@exposure_k`, `SupervisedModelTraining._validation_reference_group_shares`, primed by the grid's identity val pass); built in `_rerank_context(reranker, query_rows)` and `inference._rerank_predictions`; `"${task_dir}"` in reranker params resolves via `reranking.resolve_task_dir` (`RerankConfig.build(task_dir=)`).
- `evaluation.py` is the single implementation of the offline ranking protocol and metrics (see `docs/concepts/evaluation.md`). Training, `simulation.training.run_evaluate` and `inference.run_evaluate` all call it; never re-implement NDCG / recall / etc. elsewhere.
- `run_evaluate` writes `eval/<name>/{metrics.json,predictions.csv,per_query.parquet,plots/}` and refreshes `metadata.json` (what `list` / `results` read for ranking + ROC-AUC metrics) only for the canonical `eval/test` evaluation, so external-data evaluations never overwrite the training-time numbers.

## Documentation

The public docs live in `docs/` and are built with MkDocs Material + mkdocstrings (`make docs`, strict;
`make docs-serve` for live preview; install with `pip install -e ".[docs]"`). When you change
user-facing behavior (CLI options, training parameters, `ProjectConfig` fields, registries), update
the matching page under `docs/` in the same PR. The API reference is generated from docstrings, so keep
docstring parameters in sync with signatures — the strict build fails on mismatches. The example
tutorials include source files via `--8<--` snippets, so they never need manual syncing.
`CONTRIBUTING.md` is also included into the site (`docs/contributing.md`), so links in it must be absolute
GitHub URLs — a relative link such as `(AGENTS.md)` fails the strict build. Pushes to `main` publish to GitHub
Pages (https://marlesson.github.io/mars-rec/) while the `DOCS_DEPLOY` repository variable is `true`.

## Critical files (modify with care)

| File | Risk | Reason |
|---|---|---|
| `simulation/training.py` | **High** | Full training pipeline + `run_evaluate`. ~2.4k lines. Changes can break the entire flow. |
| `meta_config.py` | **High** | Central contract. Changes affect all projects and the dataset/training. |
| `inference.py` | **High** | Standalone inference + evaluation. Must stay aligned with training's preprocessing/index_mapping. |
| `data/dataset.py`, `data/negative_sampling.py` | **Medium** | Dataset classes and negative samplers used by every project. Changes to `__getitem__` or a sampler's draws affect training: `tests/test_negative_sampler_parity.py` pins every sampler's batches (new samplers add their own golden entry without regenerating the others) (regenerate `tests/_fixtures/negative_sampler_golden.json` only for an intended change). |
| `data/task.py` | **Medium** | Data split and preparation. Changes alter how data is divided. |
| `utils/index_mapping.py` | **Medium** | Index mapping. Errors here cause embedding lookup failures. |
| `cli.py` | **Low** | Thin Click wrappers around `run_inference` / `run_evaluate` / Luigi. |

## Global dictionaries in simulation/training.py

These dictionaries map configuration strings to Python classes:

```python
TORCH_OPTIMIZERS = {
    "adam": Adam, "adamw": AdamW, "sgd": SGD, "rmsprop": RMSprop,
    "radam": RAdam, "adadelta": Adadelta, "adagrad": Adagrad, "adamax": Adamax
}

TORCH_LR_SCHEDULERS = {
    "reduce_on_plateau": ReduceLROnPlateau, "cosine_annealing": CosineAnnealingLR,
    "cosine_warm_restarts": CosineAnnealingWarmRestarts, "step": StepLR
}

TORCH_LOSS_FUNCTIONS = {
    "bce": BCELoss, "mse": MSELoss, "nll": NLLLoss, "ce": CrossEntropyLoss,
    "bce_logits": BCEWithLogitsLoss, "bce_logits_smooth": BCEWithLogitsLossSmooth,
    "bpr": BPRLoss, "ranknet": RankNetLoss, "lambdarank": LambdaRankLoss,
    "mlm": MultiLabelMarginLoss, "focal_loss": FocalLoss,
    "implicit_feedback_bce": ImplicitFeedbackBCELoss, "dummy": DummyLoss,
    # Embedding losses (EmbeddingRecommenderLightningModule):
    "infonce": InfoNCELoss, "cosine_similarity": CosineSimilarityLoss, "hardneg_infonce": HardNegInfoNCELoss
}
# Losses that consume logits must also be listed in torch/lightning_module.py::_LOGIT_LOSSES.

TORCH_ACTIVATION_FUNCTIONS = {
    "relu": F.relu, "selu": F.selu, "tanh": F.tanh, "sigmoid": F.sigmoid, "linear": F.linear
}

TORCH_WEIGHT_INIT = {
    "lecun_normal": lecun_normal_init, "he": he_init, "xavier_normal": xavier_normal
}
```

## Environment variables

Read by the code:

| Variable | Default | Usage |
|---|---|---|
| `OUTPUT_PATH` | `"output"` (falls back to `AIP_MODEL_DIR`) | Root directory for all artifacts (`utils/files.py`) |
| `AIP_MODEL_DIR` | unset (Vertex AI sets it automatically) | GCS path for post-training upload; also a fallback for `OUTPUT_PATH` |
| `DATA_URI` | unset | Optional dataset source consumed by `entrypoint.sh` (`gs://`, `http(s)://`, or local path) |
| `DATASET_GCS_PREFIX` | unset | Optional GCS prefix (`gs://bucket/path/`) the entrypoint mirrors (rsync) into `OUTPUT_PATH/<project>/dataset/`. Used for offline-precomputed files (e.g. embedding pickles). |
| `PROJECT_NAME` | auto-detect from CLI `--project` | Forces the dataset target subdir used by `entrypoint.sh` (default: the package before `.config.` in `--project`). `EXPERIMENT_NAME` is a legacy alias. |
| `LUIGI_CONFIG_PATH` | auto (package's `luigi.cfg`) | Path to Luigi configuration; set by `cli.py` |
| `PYTHONPATH` | — | Must include the project root so `examples.*` (or your own project package) resolves |
| `PYTHONHASHSEED` | set at runtime to `seed` | Reproducibility (`training.py::seed_everything`) |
| `MARS_REC_PARALLEL_MIN_ROWS` | `2000000` | Row count from which array-column parsing / remapping uses a `multiprocessing.Pool` (`utils/utils.py::use_parallel`). Below it the work runs in-process, which is faster than spawning workers. `0` always uses the pool, a negative value never does |
| `MARS_REC_TRUST_ARTIFACTS` | unset | `1` allows `weights.ckpt` / `index_mapping.pkl` files that need full unpickling. By default they load with `torch.load(weights_only=True)` and an allow-list unpickler, which refuse anything that could run code (`utils/serialization.py`). Set it only for files you produced yourself |
| `MARS_REC_CHECKPOINT_URI` | unset; falls back to `AIP_CHECKPOINT_DIR`; `entrypoint.sh` sets `<AIP_MODEL_DIR>/checkpoints` for a GCS `AIP_MODEL_DIR` | With `resume=True`, the run dir is mirrored to `<uri>/<task_id>/` after every `last.ckpt` save (`torch/callbacks.py::LastEpochCheckpoint` → `utils/checkpoint_sync.py`, `gcloud storage rsync` for `gs://`, copy otherwise), pulled back at the start of an attempt without a local `last.ckpt`, and deleted on success. Sync errors only log |

Read by the build / deploy tooling (`Makefile`, auto-loaded from `.env`):

| Variable | Default | Sensitivity | Usage |
|---|---|---|---|
| `GCP_PROJECT` | empty | **sensitive** | Artifact Registry / Cloud Build / Vertex AI project ID |
| `GCP_REGION` | `us-central1` | neutral | GCP region |
| `GCS_BUCKET` | empty | **sensitive** | Vertex AI artifact bucket (`gs://...`) |
| `IMAGE_NAME` / `IMAGE_TAG` | `mars-rec` / `latest` | neutral | Docker image identity |

`.env` is gitignored. Use `.env.example` as the template and never
commit `.env`, service-account JSON keys, `*.pem`, or `*.key`. The
GCP-touching `make` targets (`docker-push`, `docker-pull`,
`gcp-create-repo`, `gcp-submit`, `vertex-run`) error out cleanly when
`GCP_PROJECT` / `GCS_BUCKET` are missing.

## Quick tests to validate changes

```bash
# 1. Import test (checks for broken imports)
python -c "from mars_rec.simulation.training import SupervisedModelTraining; print('OK')"
python -c "from mars_rec.inference import run_inference, run_evaluate; print('OK')"

# 2. Unit tests (CI runs `make test-ci`: same suite + branch-coverage floor)
make test
make test-ci

# 3. End-to-end test with the offline synthetic example (no download, seconds;
#    also run by tests/test_examples_e2e.py)
PYTHONPATH=src:. python examples/synthetic/run_training.py

# 4. CLI test
mars-rec run supervised \
  --project examples.movielens100k_slate.config.movielens100k_slate \
  --recommender-module-class examples.movielens100k_slate.model.ML100KSlateRanker \
  --recommender-extra-params '{"n_factors": 32, "genre_dim": 19, "hidden_size": 64}' \
  --loss-function bce_logits --negative-proportion 0.5 --epochs 2 --device cpu

# 5. Query command tests
mars-rec list
mars-rec results --project movielens100k_slate --sort-by val_loss

# 6. Inference / re-evaluation
mars-rec predict  --task-id <ID> --data data/test.parquet --output result.json
mars-rec evaluate --task-id <ID> --ranking-metrics --split test

# 7. Architecture diagram
# Each ``run supervised`` already drops ``architecture.svg`` (trace=True)
# next to the checkpoint. The CLI lets you regenerate or inspect:
mars-rec visualize --task-id <ID>                       # SVG (default), trace on
mars-rec visualize --task-id <ID> --no-trace             # static introspection only
mars-rec visualize --task-id <ID> --output /tmp/arch.svg
mars-rec visualize --task-id <ID> --mode summary         # text table
```

## Common errors and solutions

| Error | Cause | Solution |
|---|---|---|
| `ModelContractError` before training starts | `forward()` signature or output shape does not fit the input columns / loss | Read the message: it lists the columns in order, the batch shapes and the expected output. BCE/MSE → `[batch]` (use `.squeeze(-1)`); CE → `[batch, n_items]` |
| `RuntimeError: target size != input size` | `forward()` returns wrong shape for a loss the contract check does not cover | BCE/MSE → `[batch]` (use `.squeeze(-1)`); CE → `[batch, n_items]` |
| `ValueError: … lacks column(s) [...]` | A `ProjectConfig` column is not in the split CSV | Fix the column name in `ProjectConfig` or the data-prep task, then re-run with `--no-cache` |
| `ModuleNotFoundError: No module named 'examples'` (or your project package) | PYTHONPATH doesn't include project root | Run from the project root or `PYTHONPATH=. python ...` |
| `Luigi task already DONE` | A finished run with the same parameters exists (`_SUCCESS` marker) | Use `--no-cache`, delete the output directory, or change a parameter (e.g. `--observation`) |
| `KeyError` in index_mapping | INDEXABLE column not found in DataFrame | Verify ProjectConfig column names match the CSV |
| `PermissionError` on cleanup | File locked by a previous process | Manually delete the output directory |
| `issubclass() arg 1 must be a class` | `load_attr` returned an instance instead of a class | `recommender_module_class` must point to the CLASS, not an instance |
| `FileNotFoundError: weights*.ckpt` in `predict`/`evaluate` | Task dir lacks a Lightning checkpoint | Re-train, or pass the correct `--task-id` / `--model-dir` |
| `metadata.json` missing in `results` | Run was trained without `--ranking-metrics` and never re-evaluated | Run `mars-rec evaluate --task-id <ID> --ranking-metrics` |
