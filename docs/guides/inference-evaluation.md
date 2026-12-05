# Inference & evaluation

After training, every command below works from the artifacts in the run directory. Identify a run
with either option:

- `--task-id <TASK_ID>` resolves to `$OUTPUT_PATH/models/SupervisedModelTraining/results/<TASK_ID>`;
- `--model-dir <PATH>` takes the full path to a task directory (for example, one downloaded from Vertex AI).

## Listing and comparing runs

```bash
mars-rec list                                  # every run, newest first
mars-rec list --project movielens --limit 10

mars-rec results --project lastfm --sort-by val_loss
mars-rec results --metric val_loss --metric val_binary_accuracy
mars-rec results --params dropout --params n_factors    # also searches recommender_extra_params
```

```text
               date  project              model              epochs  lr     batch_size  loss_fn     val_binary_accuracy  val_loss
1  2026-05-16 13:33  movielens100k_slate  ML100KSlateRanker  8       0.001  256         bce_logits  0.799278             0.406891
2  2026-05-16 12:55  lastfm               LastFMSASRec       5       0.001  256         bce_logits  0.582535             0.675994
```

Epoch metrics (`loss`, `val_loss`, …) are those of the **best** epoch, the checkpoint that was kept and
evaluated, according to the run's `monitor_metric` and `monitor_mode`. With early stopping, the last epoch
comes `early_stopping_patience` epochs after it.

### Several seeds

One run shows one draw of the random seed, so a small difference between two configurations can be noise.
Run each configuration with several seeds and compare the means:

```bash
mars-rec run supervised --config run.toml --seeds 1,2,3
mars-rec run supervised --config run.toml --seeds 1,2,3 --learning-rate 0.05

mars-rec results --group-seeds --metric val_loss --metric ndcg@10 --sort-by ndcg@10
```

```text
   project    model        epochs  lr    n_seeds  seeds  val_loss         ndcg@10          task_id
1  synthetic  SyntheticMF  3       0.05  3        1,2,3  0.6627 ± 0.0010  0.1722 ± 0.0379  SupervisedModelTraining____256____937be14ba1 (+2)
2  synthetic  SyntheticMF  3       0.01  3        1,2,3  0.6036 ± 0.0029  0.2307 ± 0.0054  SupervisedModelTraining____256____f3c0d938ba (+2)
```

(The synthetic example with `--epochs 3`; some columns are omitted here.) The higher learning rate is
both worse and far less stable: its `ndcg@10` varies seven times more from seed to seed.

`--seeds` runs the configuration once per seed, one after the other, and stops at the first failure.
Each seed is a separate run with its own `task_id`, so finished seeds are cached. It cannot be combined
with `--seed`. `--group-seeds` merges runs whose parameters differ only in `seed` into one row: mean ±
sample standard deviation over the seeds, `n_seeds`, and the task id of the newest run (`+N` others).
Sorting uses the mean.

"Differ only in `seed`" is checked on normalised parameters
([`configuration_key`][mars_rec.run_config.configuration_key]), so two cases still merge:

- **Runs that use another run** (`${run:base.toml}`): each seed references the base run of the same
  seed, whose task id differs. The base's task id and seed are left out of the comparison. A seed
  pinned with `?seed=42` stays in it, so runs pinned to different base seeds are different
  configurations.
- **Runs trained before a parameter existed**: a parameter that is left out of the task id at its
  default (for example `run_references`, `monitor_constraint`) compares equal when it is missing or at
  its default.

The same rule applies in trade-off mode (`--budget`, `--pareto`) and to `--include-rerank-grids` rows.

## Batch prediction: `mars-rec predict`

[`run_inference`][mars_rec.inference.run_inference] loads `params.json`, `model/weights.ckpt` and
`model/index_mapping.pkl`. It preprocesses the input **the same way training does** and writes the top-k
items per user:

```bash
mars-rec predict \
  --task-id SupervisedModelTraining____64____a0cdf4af5e \
  --data data/test.parquet \
  --output result.json \
  --top-k 10 --batch-size 128 --device cpu
```

```json
{
  "top_k":  [[101, 57, 9], ["…"]],
  "k":      3,
  "user":   [1, 2],
  "time":   12.34,
  "top10s": [[101, 57, 9], ["…"]]
}
```

!!! warning "`predict` needs `[batch, n_items]` logits"
    The top-k is taken over the model's output columns, so `predict` is meant for models that score
    the whole catalogue in one forward pass (trained with `ce`, see
    [Last.fm next-item](../tutorials/lastfm-next-item.md)). Point-wise models (`[batch]`, BCE family)
    and embedding models (`[batch, dim]`, `infonce`) do not output one logit per item, so their
    `predict` output is not a recommendation list. Rank their candidates with `mars-rec evaluate --ranking-metrics`, or with
    [`score_candidates_bce`][mars_rec.inference.score_candidates_bce] /
    [`score_candidates_emb`][mars_rec.inference.score_candidates_emb].

`--data` accepts `.parquet` or `.csv`. Keep in mind:

- `top_k[i]` holds the items for `user[i]`, best first, and `k` is the `--top-k` that was used;
- `top10s` is a deprecated copy of `top_k`, named before `--top-k` existed. It is written by default
  for backward compatibility and will be removed in 0.3.0. Read `top_k`, and pass
  `--no-legacy-top10s` to drop the copy now, which halves the file;
- the result never contains [reserved index slots](../concepts/index-mapping.md#reserved-slots):
  unknown / `NaN` / pad logits are masked before the top-k is taken, so every user gets `k` real items
  (when the catalogue has at least `k` items).

## Loading artifacts safely

`model/weights.ckpt` and `model/index_mapping.pkl` are pickle files, and unpickling an arbitrary file
can run arbitrary code. `predict`, `evaluate`, `visualize` and training (when it reuses an index mapping)
therefore load them with [`mars_rec.utils.serialization`][mars_rec.utils.serialization]:

- the checkpoint with `torch.load(weights_only=True)`, which rebuilds only tensors and plain containers;
- the index mapping with an unpickler that accepts only builtin scalars and containers, `defaultdict`,
  `OrderedDict` and numpy scalars and arrays.

A file that needs any other type is refused with `UnsafeArtifactError`. Runs trained by MARS-Rec load
without changes. If you trust a file that is refused, for example one written by custom code, set
`MARS_REC_TRUST_ARTIFACTS=1` to load it with full unpickling. A warning is logged when you do.

## Re-evaluation: `mars-rec evaluate`

[`run_evaluate`][mars_rec.simulation.training.run_evaluate] rebuilds the training task from
`params.json` and runs the same `evaluate()` method as the original training. It has two flows:

=== "Original splits"

    ```bash
    mars-rec evaluate \
      --task-id <TASK_ID> \
      --ranking-metrics \
      --metric loss --metric f1_score --metric binary_accuracy \
      --split test            # val | test | all (default)
    ```

=== "External dataset"

    ```bash
    mars-rec evaluate \
      --task-id <TASK_ID> \
      --data new_test.parquet \
      --ranking-metrics
    ```

    The file must contain the target column. It is preprocessed with the training pipeline.

Each evaluation writes `metrics.json`, `predictions.csv` and `plots/` to its own
`<task_id>/eval/<name>/` directory, so evaluations never overwrite one another:

| Flow | Default `<name>` | Refreshes `metadata.json`? |
|---|---|---|
| Original splits | `test` | Yes — `list` and `results` pick the new metrics up |
| External dataset | file name of `--data` without extension (`new_test`) | No |

Pass `--name <name>` to choose the directory yourself (`test` is reserved for the original splits),
or `--output <dir>` to write the same files somewhere else. Metrics include the
[ranking evaluation](../concepts/evaluation.md) (full-catalog ranking, accuracy and beyond-accuracy
metrics at the run's `ranking_ks`, @{5, 10, 20} by default, or `--ks 1,5,10` for this evaluation only; most-popular baseline) and ROC-AUC. ROC-AUC is omitted when the evaluated
split has a single class, since it is undefined there.

`--prefilter` ranks the pool of the project's
[`CandidateProvider`][mars_rec.filtering.CandidateProvider] instead of the full catalog.

`--reranker module.Class --reranker-params '{…}'` evaluates the lists of a
[reranker](../concepts/reranking.md) (diversity, exposure fairness) applied to the model's top
`--rerank-depth` candidates. It writes to `eval/rerank-<ClassName>/` and leaves `metadata.json` alone.
`--reranker-grid grid.toml [--select 'ndcg@10:max' --constraint '…']` evaluates many configurations
with one scoring pass per split, and can pick one per family on the validation split
([grids](../concepts/reranking.md#grids-and-validation-based-selection)).
`predict` takes the same options.

## Exporting for serving: `mars-rec export`

`mars-rec export` saves the trained model in a format that runs without MARS-Rec, next to an
`export.json` manifest that describes its inputs and output:

```bash
mars-rec export --task-id <TASK_ID>                        # torch.export (.pt2), the default
mars-rec export --task-id <TASK_ID> --format torchscript
mars-rec export --task-id <TASK_ID> --format onnx          # needs: pip install onnx onnxscript
```

| Format | File | Load with | Notes |
|---|---|---|---|
| `pt2` | `model.pt2` | `torch.export.load(path).module()` | Recommended by PyTorch. No extra dependency |
| `torchscript` | `model.torchscript.pt` | `torch.jit.load(path)` | `torch.jit` is deprecated. Tracing freezes data-dependent control flow |
| `onnx` | `model.onnx` | ONNX Runtime and others | Needs `onnx` + `onnxscript`, not installed by MARS-Rec. Checked with `onnxruntime` when it is installed |

How it works:

- **What is exported.** The model's `forward`, with a dynamic batch dimension. It takes the **indexed**
  inputs in `ProjectConfig.input_columns` order and returns what `forward` returns.
- **Example inputs.** By default these are real rows of the run's validation split, built by the
  training dataset class. Array, sequence and item-metadata inputs therefore have their real shapes.
  This needs the run's dataset files (the same `OUTPUT_PATH`). Without them, a model whose inputs are
  all scalars is exported with a synthetic batch. `--data rows.csv` uses raw rows pre-processed like
  `predict` instead, but not for projects with `metadata_columns`.
- **Checks.** The exported file is reloaded and compared with the model on two batch sizes before the
  command succeeds. A mismatch fails the export.
- **Output location.** Files go to `model/export/` in the run, or to `--output`.

```json
{
  "format": "pt2",
  "file": "model.pt2",
  "example_inputs": "validation split of the run",
  "inputs": [
    {
      "name": "user_id",
      "column_type": "INDEXABLE",
      "dtype": "int64",
      "shape": [
        "batch"
      ]
    },
    {
      "name": "item_id",
      "column_type": "INDEXABLE",
      "dtype": "int64",
      "shape": [
        "batch"
      ]
    },
    {
      "name": "item_genre_vec",
      "column_type": "FLOAT_ARRAY",
      "dtype": "float32",
      "shape": [
        "batch",
        19
      ]
    }
  ],
  "output": {
    "dtype": "float32",
    "shape": [
      "batch"
    ]
  },
  "check": {
    "checked": true,
    "max_abs_diff_example": 0.0,
    "max_abs_diff_smaller": 0.0
  }
}
```

!!! warning "Pre-processing is not exported"
    The graph expects indices, not raw ids. Map raw values with the run's `model/index_mapping.pkl`
    (`0` = unknown) as training does, and serve the export together with that file.

## Architecture diagram: `mars-rec visualize`

Every training run already writes `model/architecture.svg`, tracing tensor shapes with two
training rows. The diagram draws every module (an unrecognised one under "Other modules") and
ends at the `forward()` output, so a score computed in `forward()` (a dot product) is shown too.
`mars-rec visualize` traces with rows of the run's validation split when its dataset is available,
else with a synthetic batch, whose array inputs may not have the length the model expects. To
regenerate or inspect it:

```bash
mars-rec visualize --task-id <TASK_ID>                  # SVG, traced tensor shapes
mars-rec visualize --task-id <TASK_ID> --no-trace       # static introspection only
mars-rec visualize --task-id <TASK_ID> --output /tmp/arch.svg
mars-rec visualize --task-id <TASK_ID> --mode summary   # text table
```

Every option of every command is listed in the [CLI reference](../reference/cli.md).
