# Sweeps

`mars-rec sweep` tunes a model by training variations of a base [run file](../guides/training-parameters.md#run-files)
one after the other. It then ranks them by a **validation** metric of the kept epoch. There is no
extra dependency and no search algorithm: a sweep is either a grid or one-at-a-time variations.

```bash
mars-rec sweep --config base.toml --grid sweep.toml \
  --seeds 1,2 --select val_ndcg@10:max --constraint 'val_exposure_tv@10<=0.1'
```

## The grid file

The grid file maps parameters to the lists of values to try. Model parameters live under
`recommender_extra_params`, either as dotted keys or as a nested table:

```toml
# sweep.toml
learning_rate = [0.01, 0.003]
"recommender_extra_params.dropout" = [0.0, 0.2]

[recommender_extra_params]
n_factors = [8, 32]
```

A scalar is a single value. Every configuration is checked against the task's parameters before
anything runs, so an unknown key or a bad value fails at once. The seed is swept with `--seeds`, not
in the grid.

## Modes

| `--mode` | Configurations |
|---|---|
| `grid` (default) | The Cartesian product of every list. |
| `one-at-a-time` | The base configuration, then each parameter varied alone over its values, with the other parameters at their base value. A value equal to the base value (from the base file, else the task default) is not repeated. This is the usual first pass. |

Configurations are labelled `<param>=<value>,...`, using the last part of dotted names
(`learning_rate=0.003,n_factors=8`).

## Running

- Runs go through the same code path as `mars-rec run supervised --config`. They get the same task
  ids, and `mars-rec task-id` prints the same ids. A finished run (one with a `_SUCCESS` marker) is
  reused, so re-running a sweep, or extending its grid, only trains what is missing.
- With `--seeds 1,2,3`, every configuration is trained once per seed.
- The sweep stops at the first failed run and marks the rest `skipped`. `--keep-going` trains them
  anyway. The command exits with status 1 when any run failed.
- `--dry-run` prints every configuration, its overrides, its task id and whether it is already
  done. It trains nothing.

## Ranking

The configurations are ranked by `--select` (`<metric>[:min|max]`), read at each run's **kept
epoch**, with the same rule as `mars-rec results`. The seeds of a configuration are averaged. The
default is the base file's `monitor_metric` / `monitor_mode`, or `val_loss:min` when the base file
sets neither.

Choose validation metrics. Ranking metrics such as `val_ndcg@10` are logged per epoch when the base
file monitors one, or when it sets `ranking_item_group_column` or `monitor_constraint` (see
[Selecting epochs by ranking quality](evaluation.md#selecting-epochs-by-ranking-quality)). The test
`ndcg@10` is shown for reference only (`test_ndcg@10`): ranking on it would overfit the test split.

`--constraint` (for example `'val_exposure_tv@10<=0.1'`) applies the rule of
[constrained epoch selection](evaluation.md#constrained-epoch-selection) to the configurations:
feasible configurations come first, ranked by the selection metric. When none is feasible, the
closest ones come first, flagged `feasible=False`.

## Outputs

A sweep is stored under `OUTPUT_PATH/sweeps/<sweep_id>/`. The id is a hash of the task class, the
base configuration, the grid, the mode and the seeds (`--name` sets it instead).

| File | Content |
|---|---|
| `sweep.json` | The base file (path, hash and content), the grid, mode, seeds, selection rule and constraint, and every run: label, overrides, seed, task id and status (`trained`, `reused`, `failed` or `skipped`). |
| `sweep.csv` | One row per configuration, best first: `rank`, `label`, the swept parameters, `n_seeds`, the selection and constraint metrics (seed means), `val_loss`, `test_ndcg@10`, `feasible` and `task_ids`. |

`mars-rec results --sweep <sweep_id>` restricts the usual run table to the sweep's runs, for example
with `--group-seeds`. The Python helpers are in [`mars_rec.sweep`][mars_rec.sweep].
