# Outputs & caching

## Artifact layout

Every training run writes to `$OUTPUT_PATH/models/SupervisedModelTraining/results/<task_id>/`
(`OUTPUT_PATH` defaults to `output`):

```text
<task_id>/
├── _SUCCESS                         # Empty marker written when the run finished
├── params.json                      # Every parameter of the run
├── metadata.json                    # Run summary: environment, history, test metrics, artifact list
├── model/                           # Everything inference needs — copy this folder to serve the model
│   ├── weights.ckpt                 # PyTorch Lightning checkpoint (best epoch)
│   ├── last.ckpt                    # Latest epoch, only while a --resume run is unfinished
│   ├── index_mapping.pkl            # Categorical → index mapping
│   ├── architecture.svg             # Model architecture diagram (shapes traced on 2 training rows)
│   └── summary.txt                  # Layer / parameter summary
├── training/                        # How the model was trained
│   ├── history.csv                  # Per-epoch metrics
│   ├── plot_history.png             # Training curves; the dashed line is the epoch the checkpoint kept
│   ├── lightning_logs/metrics.csv   # Raw per-step metrics
│   └── samples/
│       ├── sample_train.csv         # 100 training rows (after indexing)
│       ├── sample_train_keys.csv    # Raw key columns of those rows (when the project declares them)
│       └── sample_train_scores.csv  # Model logits for those rows
└── eval/                            # One sub-directory per evaluation
    ├── test/                        # Post-training evaluation on the original test split
    │   ├── metrics.json             # Point-wise, ranking (+ baseline, protocol, confidence intervals), ROC-AUC, classification_threshold
    │   ├── predictions.csv          # Top-k items per ranking query (ranking_metrics=True)
    │   ├── per_query.parquet        # Per-query ndcg / hit_rate / recall / … @k, for `mars-rec compare`
    │   └── plots/
    │       ├── scores.png           # Score distribution of the ranked candidates (ranking_metrics=True)
    │       ├── ranking_metrics.png  # Model vs popularity for every <metric>@k (ranking_metrics=True)
    │       ├── group_exposure.png   # Item-group shares vs target + recall per group (ranking_item_group_column)
    │       ├── confusion_matrix.png # Binary targets only
    │       ├── roc_curve.png        # Binary targets only
    │       └── precision_recall_curve.png
    └── <name>/                      # `mars-rec evaluate --data <file> [--name <name>]`, same layout
```

## Plots

Every figure shares one layout and palette (`mars_rec.utils.style`, also used by
`architecture.svg`): a header with the model, the chart and a gray line with the run id and its
main parameters; blue for train and for the model, red for validation, gray for every reference
(a baseline, a random classifier, a mean).

- **`plot_history.png`** (`plot_history.jpg` in runs before 0.3): one panel per training metric with its validation curve. A
  `monitor_metric` that only exists on validation (`val_ndcg@10`) gets its own panel, first. The
  dashed line in every panel, and the ring on the monitored curve, mark the epoch the checkpoint
  kept (best `monitor_metric` for `monitor_mode`), the same epoch as `metadata.json`
  `history.best_epoch`.
- **`ranking_metrics.png`**: grouped bars, model next to the popularity baseline, one panel per
  metric family and one pair of bars per `k`. Accuracy panels label the relative difference to
  the baseline. A family equal to an earlier one at every `k` (`recall` and `hit_rate` with one
  relevant item per query, `map` and `mrr`) is drawn once. Error bars are the 95% bootstrap
  intervals over users (`ranking_confidence_intervals` in `metrics.json`, see
  [Confidence intervals](evaluation.md#confidence-intervals)); each relative difference has its own
  interval below it, in bold when that interval excludes 0. The item-group metrics are not drawn
  here; they have their own figure.
- **`group_exposure.png`** (with `ranking_item_group_column`): each item group's share of the
  exposure at k = 10 for the model and the popularity baseline, with the target share as a tick,
  and the recall per group. The header holds TV, min share/target, RSP and REO. See
  [Item-group exposure](evaluation.md#item-group-exposure).
- **`scores.png`**: the raw `recommendation_score` of the ranked candidates, as two densities: the
  relevant items (blue) and a sample of up to 200,000 other candidates (gray), with their medians and
  `P(rel > other)`, the share of (relevant, other) pairs, pooled over all queries, that the model
  orders correctly. The x-axis says what the score is: a logit for `bce_logits`, `bpr`, `ce`, ..., a
  probability for `bce`.
- **`confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`**: one operating
  threshold for all three, chosen on the **validation** split (maximum of TPR - FPR, which does
  not depend on the class balance) and saved in `metrics.json` as
  `classification_threshold: {"threshold": ..., "source": "validation"}`. The figures never pick
  their operating point on the test data they show. When the validation split cannot be scored,
  the threshold is `0.5` with `source: "default"`. The confusion matrix also shows the positive
  rate of the test rows next to the validation one: a model trained with many sampled negatives
  gives low probabilities, so `0.5` would predict almost every row negative.

`mars-rec list` and `mars-rec results` read `params.json`, `training/history.csv` and
`metadata.json`. `metadata.json` summarises the canonical `eval/test` evaluation only: evaluating
external data writes to its own `eval/<name>/` directory and never overwrites it (see
[Re-evaluation](../guides/inference-evaluation.md#re-evaluation-mars-rec-evaluate)).

Every path is built by a helper in [`mars_rec.utils.files`](../reference/api/utils.md), so code that
needs an artifact should call those helpers (`get_history_path`, `find_checkpoint`,
`get_eval_dir`, …) rather than joining file names onto the task directory.

TensorBoard logs (with `mars-rec[tensorboard]`) go to `$OUTPUT_PATH/tensorboard_logs/<task_id>/`,
outside the task directory, so a single `tensorboard --logdir $OUTPUT_PATH/tensorboard_logs`
compares every run.

### Runs from older versions

Runs trained before this layout keep every file flat in `<task_id>/` (`weights.ckpt`,
`history.csv`, `test_set_predictions.csv`, …). `predict`, `evaluate`, `visualize`, `list` and
`results` still read them: each helper falls back to the flat file when the new one does not exist.
Re-evaluating an old run writes its new results to `eval/test/`.

## Task id

The `<task_id>` (e.g. `SupervisedModelTraining____256____1ab7b0e50e`) is derived from a **hash of
the task parameters**. Two runs with identical parameters share the same id and directory.

## Caching and `--no-cache`

Luigi considers a training task **done** when its `_SUCCESS` marker exists. The marker is the last
thing a run writes, so re-running an identical command after a finished run is a no-op, while a
run that was killed mid-way (its directory exists, the marker does not) is trained again. Runs from
versions that predate the marker count as done when they have a checkpoint and `metadata.json`.

To force a re-run of a finished task, use one of these:

- `mars-rec run supervised --no-cache ...` invalidates the data-prep and training outputs
  (`task.invalidate_cache()`) before scheduling;
- change any parameter, for example `--observation "retry"` (free text that becomes part of the hash);
- delete the task directory manually.
