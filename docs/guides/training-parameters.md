# Training parameters

Every parameter below is a Luigi parameter of
[`SupervisedModelTraining`][mars_rec.simulation.training.SupervisedModelTraining]. You can set it
as a keyword argument in Python, or as a kebab-case flag on the CLI (`learning_rate` →
`--learning-rate`). Dict and list values are passed as JSON:

```bash
mars-rec run supervised \
  --project examples.movielens.config.movielens \
  --recommender-module-class examples.movielens.model.MovieLensNCF \
  --recommender-extra-params '{"n_factors": 32}' \
  --metrics '["loss", "binary_accuracy"]' \
  --learning-rate 0.0005
```

## Run files

Instead of flags, you can keep the parameters of an experiment in a run file (`.toml`, `.yaml`/`.yml`
or `.json`) and version it with your project. Use the parameter names as keys. Write them in
`snake_case` or `kebab-case`. Tables and mappings are dict parameters and arrays are list parameters:

```toml
# run.toml
project = "examples.movielens.config.movielens"
recommender_module_class = "examples.movielens.model.MovieLensNCF"
learning_rate = 0.0005
metrics = ["loss", "binary_accuracy"]
ranking_metrics = true

[recommender_extra_params]
n_factors = 32
```

```bash
mars-rec run supervised --config run.toml
mars-rec run supervised --config run.toml --learning-rate 0.001   # flags override the file
```

In Python, [`load_run_config`][mars_rec.run_config.load_run_config] returns the same parameters:

```python
from mars_rec.run_config import load_run_config
from mars_rec.simulation.training import SupervisedModelTraining

task = SupervisedModelTraining(**load_run_config("run.toml"))
```

The file is checked before anything runs. An unknown key fails with a suggestion
(`'learnig_rate' (did you mean 'learning_rate'?)`), and so does a value the parameter cannot parse.
Otherwise a typo would be ignored and the run would use the default. A run started from a file gets the
same `task_id` and `params.json` as the same run given as flags. YAML files need PyYAML. TOML and JSON
need nothing extra. `examples/synthetic/run.toml` is a complete example.

To train variations of a run file (a grid, or one parameter at a time) and rank them on validation,
use [`mars-rec sweep`](../concepts/sweeps.md).

!!! info "Parameters define the task id"
    The run's `task_id` is a hash of these values. Changing any of them, `observation` included,
    produces a new run directory. See [Outputs & caching](../concepts/outputs.md).

To get that id without running anything (e.g. in a script that drives a sweep and then reads
`output/models/SupervisedModelTraining/results/<task_id>/`), use `mars-rec task-id`. It takes the same
`--task-class`, `--config` and flags as `run supervised` and resolves them the same way:

```bash
mars-rec task-id --config run.toml --seed 7
# SupervisedModelTraining____256____983caffa2e
mars-rec task-id --config run.toml --seed 7 --json
# {"task_id": "...", "task_family": "SupervisedModelTraining", "task_dir": "output/models/...", "complete": false}
```

`complete` is `true` once the run has written its `_SUCCESS` marker. The command creates no directory
and does not start Luigi.

The commands that act on a finished run (`evaluate`, `predict`, `export`, `visualize` and `compare`)
also accept the run file itself instead of a task id, as `run:<file>[?param=value&...]`:

```bash
mars-rec run supervised --config configs/rel.toml --seeds 7,13
mars-rec evaluate --task-id "run:configs/rel.toml?seed=7" --reranker-grid grid.toml
mars-rec compare --units "run:configs/rel.toml?seed=7:grid/mmr__lam=0.3,run:configs/ffp.toml?seed=7"
```

- The reference resolves exactly like `mars-rec task-id --config <file>` with the query string as flags
  (`?seed=7&epochs=3` is `--seed 7 --epochs 3`). The command prints the resolved task id on stderr.
- The path is relative to the **current directory**.
- The run must be finished (`_SUCCESS`). Otherwise the command fails with the resolved task id, the
  missing marker and the `run supervised` command that trains it.
- In `compare --units`, a `:<grid>/<config>` suffix after the reference names a reranker-grid
  configuration of that run. Quote the argument: `?` and `&` are special in the shell.
- References resolve against `SupervisedModelTraining`, like `--task-id` itself.

### Runs that use another run

A model sometimes needs the output of another run: a teacher for distillation, pretrained
embeddings, a candidate generator. Point to that run's file with `${run:<file>}` in
`recommender_extra_params`. The model receives the referenced run's directory:

```toml
# student.toml
project = "examples.movielens.config.movielens"
recommender_module_class = "my_project.model.Student"

[recommender_extra_params]
n_factors = 16
teacher_dir = "${run:teacher.toml}"            # the run of teacher.toml with this run's seed
encoder_dir = "${run:encoder.toml?seed=42}"     # always the seed-42 run of encoder.toml
```

```bash
mars-rec run supervised --config student.toml --seeds 1,2,3
```

- The path is relative to the file that holds the reference. Referenced files may reference
  other files; a cycle is an error.
- The referenced run gets **this run's seed**, so `--seeds 1,2,3` pairs each student with the teacher
  of the same seed. Pin parameters with a query string: `?seed=42&epochs=5`. Nothing else is
  passed on: the referenced file defines its own run.
- The referenced run is a Luigi dependency. It is trained first when it has no `_SUCCESS` marker
  and reused when it has.
- The run records each reference (task family, task id and parameters, plus `pinned` when the query
  string pins any) in `run_references`, and the
  value becomes the placeholder `run-ref://<key>`. The model, `predict`, `export` and `visualize`
  receive `OUTPUT_PATH/models/<family>/results/<task_id>`, so moving the outputs does not change
  the task id. Changing the referenced file changes the dependent run's task id.
- References are only allowed in `recommender_extra_params`, and they must be the whole value.

`mars-rec task-id --json` lists the referenced runs (`run_references`, with their task ids and
whether they are complete), and `mars-rec sweep --dry-run` prints them for each configuration.

## Project and model

| Parameter | Default | Description |
|---|---|---|
| `project` | *required* | Dotted path to a `ProjectConfig` instance (e.g. `examples.movielens.config.movielens`) |
| `recommender_module_class` | *required* | Dotted path to the model **class** |
| `recommender_extra_params` | `{}` | Keyword arguments for the model constructor |
| `observation` | `""` | Free-form note. It is part of the hash, so changing it forces a new run |
| `load_index_mapping_path` | `None` | Task directory of a previous run whose `index_mapping.pkl` should be reused |
| `seed` | `42` | Random seed (also sets `PYTHONHASHSEED`). `mars-rec run supervised --seeds 1,2,3` runs one run per seed. See [Several seeds](inference-evaluation.md#several-seeds) |

## Optimisation

| Parameter | Default | Description |
|---|---|---|
| `epochs` | `100` | Maximum number of epochs |
| `batch_size` | `500` | Batch size |
| `learning_rate` | `0.001` | Learning rate |
| `optimizer` | `adam` | `adam`, `adamw`, `sgd`, `rmsprop`, `radam`, `adadelta`, `adagrad`, `adamax` |
| `optimizer_params` | `{}` | Extra kwargs for the optimizer |
| `lr_scheduler` | `""` | `""` (none), `reduce_on_plateau`, `cosine_annealing`, `cosine_warm_restarts`, `step` |
| `lr_scheduler_params` | `{}` | Extra kwargs for the scheduler. For `reduce_on_plateau`, `monitor` / `interval` / `frequency` are consumed by Lightning |
| `loss_function` | `bce` | See [loss functions](#loss-functions) |
| `loss_function_params` | `{}` | Extra kwargs for the loss |
| `gradient_norm_clipping` | `0.0` | Max gradient norm (`0` disables clipping) |
| `gradient_norm_clipping_type` | `2` | Norm type |
| `early_stopping_patience` | `5` | Epochs without improvement before stopping |
| `early_stopping_min_delta` | `0.001` | Minimum change that counts as an improvement |
| `monitor_metric` | `val_loss` | Metric monitored for early stopping and checkpointing. `val_<ranking metric>` (e.g. `val_ndcg@10`) ranks the validation split every epoch; see [Selecting epochs by ranking quality](../concepts/evaluation.md#selecting-epochs-by-ranking-quality) |
| `monitor_mode` | `min` | `min` or `max`. Must be `max` for higher-is-better ranking metrics |
| `monitor_constraint` | `""` | Comma-separated `<metric><op><value>` clauses (e.g. `val_exposure_tv@10<=0.1`): the kept epoch is the best `monitor_metric` among the epochs satisfying them, or the closest when none does. See [Constrained epoch selection](../concepts/evaluation.md#constrained-epoch-selection). Not part of the `task_id` while empty |
| `ranking_scoring` | `auto` | `auto` ranks point-wise models through `encode_query` / `score_matrix` when they implement them; `expand` always scores one `forward()` row per (query, item). Not part of the `task_id` while `auto` |
| `ranking_item_group_column` | `""` | Column of the splits holding each item's group (a list value puts an item in several groups). Adds the [item-group exposure metrics](../concepts/evaluation.md#item-group-exposure) to the test ranking evaluation. Not part of the `task_id` while empty. Also ranks the validation split every epoch, logging `val_<exposure metric>` to `history.csv` |
| `ranking_group_target` | `uniform` | Target exposure share: `uniform`, `catalog` (each group's share of the catalogue) or JSON weights (`[1, 2, 1]` in sorted label order, or `{"Drama": 2}`). Not part of the `task_id` while `uniform` |
| `ranking_group_position_weight` | `uniform` | Exposure of rank r in the share metrics: `uniform` (1 inside the top-k) or `dcg` (`1/log2(r+1)`). Not part of the `task_id` while `uniform` |
| `ranking_ks` | `[5, 10, 20]` | Cut-offs of every ranking evaluation (test, per-epoch `val_<metric>@k`, group exposure, reranker grids). E.g. `[1, 5, 10]` for slate re-ranking. `monitor_metric` / `monitor_constraint` must use one of them. Not part of the `task_id` at the default |
| `ranking_exposure_k` | unset | Exposure cut-off given to rerankers (`RerankContext.exposure_k`) and shown in `group_exposure.png`; one of `ranking_ks`. Unset: the smallest `k ≥ 10`, else the largest. Not part of the `task_id` while unset |
| `val_ranking_sample_size` | `2000` | Validation queries ranked per epoch when `monitor_metric` is a ranking metric. Not part of the `task_id` while `2000` |
| `precision` | `""` | Lightning precision (`32-true`, `16-mixed`, `bf16-mixed`). Empty means `16-mixed` on CUDA and `32-true` elsewhere |
| `accumulate_grad_batches` | `1` | Optimizer step every N batches, for an effective batch of N × `batch_size` without the memory. Not part of the `task_id` while `1` |
| `torch_compile` | `False` | Compile the model for training (`nn.Module.compile`). The checkpoint is the plain model's, so inference is unchanged. Not part of the `task_id` while `False` |
| `torch_compile_params` | `{}` | Keyword arguments for `torch.compile`, e.g. `{"mode": "reduce-overhead"}` or `{"dynamic": true}` |
| `resume` | `False` | Make the run resumable. See [Resuming a killed run](#resuming-a-killed-run). Not part of the `task_id` |
| `train_sample_weights_provider` | `""` | `"module.path:func"` that returns per-row sampling weights for the train loader |

### Loss functions

| Name | Class |
|---|---|
| `bce` / `bce_logits` / `bce_logits_smooth` | `BCELoss` / `BCEWithLogitsLoss` / label-smoothed BCE-with-logits |
| `mse`, `nll`, `ce`, `mlm` | `MSELoss`, `NLLLoss`, `CrossEntropyLoss`, `MultiLabelMarginLoss` |
| `focal_loss`, `implicit_feedback_bce` | `FocalLoss`, `ImplicitFeedbackBCELoss` |
| `bpr`, `ranknet`, `lambdarank` | Pairwise / listwise ranking losses |
| `infonce`, `hardneg_infonce`, `cosine_similarity` | Embedding losses (require `EmbeddingRecommenderLightningModule`) |
| `dummy` | `DummyLoss` (for models that compute their own loss) |

For the `forward()` output shape each loss expects, see [Models](../concepts/models.md#forward-output-shape).

## Resuming a killed run

A run that dies midway (machine restart, OOM killer, `kill -9`, preemption) is never marked as done, so
running the same command again starts it over. With `--resume` it continues where it stopped instead:

```bash
mars-rec run supervised --config run.toml --resume   # first attempt, killed at epoch 7
mars-rec run supervised --config run.toml --resume   # same command: "Resuming from model/last.ckpt: epochs 0-6 done"
```

- **While training,** `--resume` also writes `model/last.ckpt` after every epoch: model, optimizer,
  LR scheduler, epoch counter and the early-stopping / best-checkpoint state. This costs one extra
  checkpoint write per epoch, so it is off by default.
- **On the next attempt,** if `model/last.ckpt` exists, training continues from the epoch after it.
  `history.csv` still covers the whole run, and `weights.ckpt` stays the best epoch of the whole run.
  Without the file it trains from scratch.
- **When the run succeeds,** `last.ckpt` is deleted, so the artifacts are the same as without `--resume`.
- **When a Python error fails the run,** the run directory is kept so it can be resumed. Without
  `--resume` it is deleted, as before.
- **The `task_id` does not change.** `resume` is not part of it, so the resumed run is the same run
  and keeps its cache.

A resumed run is not bit-identical to an uninterrupted one: the random draws (negative sampling,
shuffling) after the restart differ.

By default the state lives only in the run directory, which is enough on the same machine or a
persistent disk. When the next attempt runs on another machine with an empty disk, as with a preempted
Spot VM, set `MARS_REC_CHECKPOINT_URI` to a `gs://` prefix (it uses the `gcloud` CLI) or a shared
directory. The run is mirrored to `<uri>/<task_id>/` after every epoch, restored from there when no local
`last.ckpt` exists, and deleted there when the run succeeds. Vertex AI's `AIP_CHECKPOINT_DIR` is used when
`MARS_REC_CHECKPOINT_URI` is unset. The Docker entrypoint sets it up for you; see
[Spot preemption](docker-vertex.md#spot-preemption-and-resume).

## Data split and sampling

| Parameter | Default | Description |
|---|---|---|
| `test_size` | `0.2` | Fraction held out as test |
| `test_split_type` | `random` | `random` or `time` |
| `val_size` | `0.2` | Fraction of the remaining rows used for validation |
| `dataset_split_method` | `time` | `time`, `holdout`, `column`, `k_fold` (see [Pipeline](../concepts/pipeline.md#2-data-preparation)) |
| `n_splits` / `split_index` | `5` / `0` | K-fold configuration |
| `split_strategy` | `global` | `global`, `column`, `per_user_ratio`, `per_user_time` or `date` (see [Split strategies](../concepts/pipeline.md#split-strategies)). The parameters below only apply to their strategy and are not part of the `task_id` at their defaults |
| `split_column` / `split_values` | `split` / `{"train": "train", "val": "val", "test": "test"}` | `column`: the column holding each row's split and the value(s) of each split |
| `split_seed` / `min_user_interactions` | `-1` / `3` | `per_user_ratio`: shuffle seed (`-1` uses `seed`); users with fewer rows stay in train (also `per_user_time`) |
| `n_test_per_user` / `n_val_per_user` | `1` / `1` | `per_user_time`: last rows of each user for test / validation |
| `val_start` / `test_start` | `""` | `date`: boundaries (numbers or ISO dates) on `timestamp_property` |
| `negative_proportion` | `0.0` | Share of sampled negatives in the epoch (negative-sampling dataset classes, `negative_pairing="random"`) |
| `negative_pairing` | `random` | `random`: negatives built on random interaction rows (usually other users). `paired`: each positive is followed by `negatives_per_positive` negatives on its own row, in whole-group batches, so `bpr` / `ranknet` / `lambdarank` pair per user. See [Pairwise losses](../concepts/models.md#pairwise-losses-and-paired-negatives). Not part of the `task_id` while `random` |
| `negatives_per_positive` | `1` | Negatives per positive with `negative_pairing="paired"`. Not part of the `task_id` while `1` |
| `sampling_strategy` | `none` | `none`, `oversample` (add rows drawn with replacement until classes reach the majority size), `undersample` (keep a random subset down to the minority size) |
| `balance_fields` | `[]` | Columns to balance on (defaults to `ProjectConfig.default_balance_fields`) |
| `sampling_proportions` | `{}` | Per-class target proportions, as `{field: {class: proportion}}`. Class keys may be JSON strings (`{"label": {"0": 0.25, "1": 0.75}}`); classes left out are not resampled |
| `use_sampling_in_validation` | `False` | Also balance the validation split |
| `eq_filters` / `neq_filters` / `isin_filters` | `{}` | Row filters applied before the split |
| `sample_size` | `-1` | Subsample the raw data (`-1` keeps all) |
| `minimum_interactions` | `5` | Minimum interactions per entity (used by data-prep tasks that support it) |
| `data_frames_preparation_extra_params` | `{}` | Extra kwargs for the project's data-prep task (e.g. `column_stratification`) |

## Evaluation

| Parameter | Default | Description |
|---|---|---|
| `metrics` | `["loss"]` | Metrics logged during training (see [`METRIC_REGISTRY`](extending.md#adding-a-metric)) |
| `ranking_metrics` | `False` | Run the [ranking evaluation](../concepts/evaluation.md) on the test split (accuracy + beyond-accuracy metrics at `ranking_ks`, popularity baseline, ROC-AUC) |
| `sample_size_eval` | `None` | Cap the number of ranking queries (and ROC-AUC rows) evaluated. Full-catalog scoring costs `queries × catalog` forward passes |

## Hardware and data loading

| Parameter | Default | Description |
|---|---|---|
| `device` | auto | `cpu`, `cuda` or `mps`. Auto-detected in that order of preference: CUDA, MPS, CPU. `cuda` uses the first visible GPU: pick another one with `CUDA_VISIBLE_DEVICES` (e.g. `CUDA_VISIBLE_DEVICES=1 mars-rec run supervised ...`) |
| `generator_workers` | `0` | DataLoader `num_workers` |
| `pin_memory` | `False` | DataLoader `pin_memory` |

For the authoritative and complete list, see the
[`mars_rec.simulation.training` API reference](../reference/api/training.md).
