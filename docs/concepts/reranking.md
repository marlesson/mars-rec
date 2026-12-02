# Re-ranking

A **reranker** reorders the model's top candidates after scoring. Typical uses are diversity
(spread genres or embeddings over the list), calibration, and exposure fairness (give item groups a
target share of the exposure over many requests). Rerankers run in two places:

- `mars-rec evaluate --reranker …` evaluates the re-ranked lists with the full
  [ranking protocol](evaluation.md) and writes them to their own `eval/<name>/` directory;
- `mars-rec evaluate --reranker-grid …` evaluates a grid of configurations with one scoring pass and
  picks one per family on validation ([grids](#grids-and-validation-based-selection));
- `mars-rec predict --reranker …` re-ranks the served top-k.

```bash
mars-rec evaluate --task-id <TASK_ID> \
  --reranker mars_rec.reranking.MMRReranker \
  --reranker-params '{"similarity_column": "genre", "lambda_": 0.7}' \
  --rerank-depth 100
```

## How it works

For every query, the model ranks the candidates exactly as in the plain evaluation (same candidates,
seen items removed, same random tie-break). The first `--rerank-depth` items, which is at least the
largest cutoff (20), are handed to the reranker together with their scores. The reranker returns the
items to serve, best first, and the metrics are computed on those lists. The most-popular baseline is
not re-ranked.

The tie-break draws one random number per candidate whatever the depth is, so the first 20 items of
the re-ranking pool are exactly the plain top 20. Evaluating with
[`IdentityReranker`][mars_rec.reranking.IdentityReranker] therefore reproduces the model's metrics
exactly.

A re-ranked evaluation is written to `eval/rerank-<ClassName>/` by default (`--name` picks another
directory). `test` is refused, so `metadata.json`, which `list` and `results` read, always holds the
model's own numbers. The reranker class, its parameters, the depth and the replay order are recorded
under `ranking_protocol.reranker` in `metrics.json`, next to the re-ranked `ranking_metrics`. Compare
them with `eval/test/metrics.json` to see what the re-ranking costs in accuracy and buys in
diversity, coverage or exposure.

## Grids and validation-based selection

Comparing rerankers, or tuning one, means evaluating many configurations on the same lists.
`--reranker-grid` does this with **one model scoring pass per split**: every configuration re-ranks
the same top `--rerank-depth` candidates, each with a fresh reranker instance (stateful ones replay
the same stream independently). Each grid row is identical to a single `--reranker` evaluation of
that configuration.

```toml
# grid.toml: one [[rerankers]] entry per family, list values are swept (Cartesian product)
[[rerankers]]
name = "mmr"
reranker = "mars_rec.reranking.MMRReranker"
params = { similarity_column = "genre", lambda_ = [0.3, 0.5, 0.7, 0.9] }

[[rerankers]]
name = "fair"
reranker = "mars_rec.reranking.ExposureControllerReranker"
params = { group_column = "genre", strength = [0.5, 1.0, 2.0, 5.0] }
```

```bash
mars-rec evaluate --task-id <TASK_ID> --reranker-grid grid.toml \
  --select 'ndcg@10:max' --constraint 'exposure_tv@10<=0.05'
```

- The file can be TOML, YAML or JSON. It holds either one entry (`reranker`, `params`, `name`) or a
  `rerankers` list. A list-valued parameter is a list of values to try. Write a parameter that is
  itself a list as `[[...]]`.
- Configurations are named `<name>__<param>=<value>_...`, using only the swept parameters
  (`mmr__lambda_=0.7`). `name` (by default the class name) is the configuration's **family**.
- An `identity` configuration ([`IdentityReranker`][mars_rec.reranking.IdentityReranker]) is always
  evaluated first. It is the model's own ranking, so it serves as the reference.
- `--split all` (the default) evaluates both splits. The validation split uses train interactions as
  the seen items, and the test split uses train and validation, as in the training's evaluation.

Group exposure metrics (`exposure_tv@k`, `group_share_<g>@k`, ...) need the run's
`ranking_item_group_column` (see [evaluation](evaluation.md)).

**Selection.** Picking the configuration on test numbers overfits the test set. `--select` instead
chooses one configuration **per family** on the **validation** split: the best objective among the
configurations that satisfy `--constraint`, with the same rule as
[constrained epoch selection](evaluation.md) (when none is feasible, the closest one, flagged
`feasible=False`). The chosen configuration is then reported on test.

The grid writes to `eval/<name>/rerank/`, where `--name` defaults to `rerank-grid`:

| File | Content |
|---|---|
| `summary.csv` | One row per split and configuration: `split`, `config`, `family`, `reranker`, `params` and every ranking / group metric. |
| `selection.csv` | With `--select`: per family, the chosen `config`, `feasible`, and its `val_<metric>` / `test_<metric>` values. |
| `<split>/<config>/metrics.json`, `per_query.parquet` | The full evaluation of one configuration. |

Paired significance tests between configurations of one run use `mars-rec compare --grid`:

```bash
mars-rec compare --task-ids <TASK_ID> --grid rerank-grid \
  --configs identity,fair__strength=2 --metric ndcg@10 --grid-split test
```

In Python, use [`run_rerank_grid`][mars_rec.simulation.training.run_rerank_grid] with a path, a
mapping or a list of [`RerankConfig`][mars_rec.reranking.RerankConfig].

## Kinds of rerankers

| Kind | Flag | Replay |
|---|---|---|
| Stateless | (default) | Each query on its own. |
| Stateful | `stateful = True` | Queries are replayed in stream order: by the project's `timestamp_column_name` when the evaluated rows have it, else in query order. After every served list, `observe(served_items)` is called, so the state shapes the next list. |
| Batch | `batch = True` | `rerank_batch` re-ranks blocks of `--rerank-block-size` queries jointly, in stream order. The last block holds the remainder. |

`reset(context)` is called before every evaluation, so state never leaks from one evaluation into the
next. The [`RerankContext`][mars_rec.reranking.RerankContext] holds:

- `item_attributes`: `{column: values}` with `values[item_idx]` the item's value, for the columns the
  reranker lists in `required_item_columns()`. They are read from the run's split CSVs and then the
  metadata CSV, next to the item column, so they do not need to be model inputs. The first non-empty
  value of an item wins. This is the same reader as the evaluation's `ranking_item_group_column`.
  String values that hold a list are parsed. Numeric lists (`"[0.1, 0.2]"`) become float vectors, and
  other lists (`"['SciFi', 'Horror']"`) stay Python lists, for example multi-label groups;
- `rng`: a `numpy.random.Generator` seeded with the run's `seed`, so random rerankers are
  reproducible;
- `n_items` and `catalog`;
- `task_dir`: the evaluated run's directory (`None` outside a run), to read its `metadata.json` or
  `params.json` through `mars_rec.utils.files`.

A reranker gets more only when it asks for it with a class attribute, so the default path costs
nothing:

| Attribute | Receives |
|---|---|
| `needs_model = True` | `context.model`: the trained module in `eval()` mode, on the evaluation device. |
| `needs_inputs = True` | `query.inputs`: the query's model inputs as the evaluation scored them, one row per tensor, in `forward()` order. |
| `needs_validation_reference = True` | `context.reference_group_shares`: `{group: share}`, each item group's exposure share (`group_share_<g>@k`, at `context.exposure_k`) in the **plain** ranking of the **validation** split. It needs `ranking_item_group_column`. |

All three are filled by `mars-rec evaluate --reranker`, `--reranker-grid` and `predict --reranker`.
The validation reference is computed on validation whatever split is re-ranked, so test numbers
never leak. A grid reuses the identity configuration's validation pass, and the other flows score
validation once more. A reranker that asks for something the context cannot provide fails before the
first query.

`"${task_dir}"` in a reranker parameter (`--reranker-params` or a grid value) is replaced by the run's
directory, so one grid file serves every run. Configuration names keep the placeholder, so they are
the same across runs.

## Built-in rerankers

| Class | Parameters | What it does |
|---|---|---|
| [`IdentityReranker`][mars_rec.reranking.IdentityReranker] | — | Keeps the model's order (a sanity check). |
| [`MMRReranker`][mars_rec.reranking.MMRReranker] | `similarity_column`, `lambda_=0.7` | Maximal marginal relevance: greedily picks `λ·rel − (1−λ)·max sim` to the items already picked. Cosine similarity for vector columns, equality for categorical ones. |
| [`ExposureControllerReranker`][mars_rec.reranking.ExposureControllerReranker] | `group_column`, `target="uniform"`, `strength=1.0`, `group_aggregate="mean"`, `exposure_k=None`, `position_weight=None`, `mode="absolute"` | Stateful, FairCo-style proportional controller: boosts groups whose share of the served exposure (DCG weights) is below `target` (`uniform`, `catalog` or `{group: weight}`). Groups are parsed like the evaluation's ([`ItemGroups.from_values`][mars_rec.evaluation.ItemGroups.from_values]), so labels, multi-label membership and the `catalog` target match `ranking_item_group_column`. A multi-label item counts for each of its groups. Its boost is the mean (or `max`) of its groups' errors. |

`rel` is the model score min-max normalised within the query.

### What the exposure controller tracks

The controller compares the exposure each group has received so far with the target, and boosts the
groups that are behind. By default, it counts **every served item** (`max(ks)` = 20 per list in the
evaluation) with **DCG weights**. The metric it is usually meant to drive, `exposure_tv@k`, counts
the **top `k`** items with **uniform** weights (unless `ranking_item_group_column` is used with
`ranking_group_position_weight=dcg`). The two quantities differ. For example, a list whose top 10 is
all group `a` and whose ranks 11–20 are all group `b` looks partly balanced to the default state,
while `exposure_tv@10` sees only group `a`.

To make the controller track the reported metric, give it the evaluation's settings:

```toml
[[rerankers]]
name = "fair"
reranker = "mars_rec.reranking.ExposureControllerReranker"
params = { group_column = "genre", target = "catalog", exposure_k = "eval", position_weight = "eval", strength = [1.0, 3.0, 10.0] }
```

- `exposure_k = "eval"` counts the first `k` served items, with `k` the smallest evaluated cut-off
  ≥ 10 (`RerankContext.exposure_k`). An integer sets it directly.
- `position_weight = "eval"` uses the run's `ranking_group_position_weight`. `"uniform"` and `"dcg"`
  set it directly.
- `mode = "relative"` uses the relative error `(w_g − x_g) / max(w_g, relative_eps)`. Groups with a
  small target then get a boost comparable to large groups, without a huge `strength`.

The defaults (`None`, `None`, `"absolute"`) keep the original behaviour, so existing grids give the
same numbers.

## Writing your own

Subclass [`Reranker`][mars_rec.reranking.Reranker] in your project and pass its dotted path:

```python
import numpy as np
from mars_rec.reranking import Reranker


class NoveltyBoost(Reranker):
    """Pushes rarely served items up a little."""

    stateful = True

    def __init__(self, weight: float = 0.1):
        self.weight = weight

    def reset(self, context):
        super().reset(context)
        self.served = np.zeros(context.n_items)

    def rerank(self, query, n):
        bonus = -self.weight * np.log1p(self.served[query.candidates])
        return np.argsort(-(query.scores + bonus), kind="stable")[:n]

    def observe(self, served_items):
        self.served[served_items] += 1
```

```bash
mars-rec evaluate --task-id <TASK_ID> --reranker my_project.rerank.NoveltyBoost --reranker-params '{"weight": 0.2}'
```

### A model-aware, stateful reranker

A model can learn a state-conditioned correction, for example a head `c(u, x)` that maps the query and
the exposure served so far to per-group score offsets. Serving it means calling the trained model on
each query's inputs during the stateful replay:

```python
import numpy as np
import torch
from mars_rec.evaluation import ItemGroups
from mars_rec.reranking import Reranker


class ExposureHeadReranker(Reranker):
    """score = r + c(u, x_live)[g]: the model's correction head, fed the exposure served so far."""

    stateful = True
    needs_model = True
    needs_inputs = True
    needs_validation_reference = True  # optional: start x_live at the plain ranking's val shares

    def __init__(self, group_column: str = "genre", scale: float = 1.0):
        self.group_column = group_column
        self.scale = scale

    def required_item_columns(self):
        return [self.group_column]

    def reset(self, context):
        super().reset(context)
        groups = ItemGroups.from_values(context.attribute(self.group_column))
        self.member = groups.membership  # [n_items, n_groups]
        ref = context.reference_group_shares
        self.exposure = np.array([ref[g] for g in groups.labels]) * context.exposure_k

    def rerank(self, query, n):
        model = self.context.model
        x_live = torch.as_tensor(self.exposure / max(self.exposure.sum(), 1e-9), dtype=torch.float32)
        with torch.no_grad():
            offsets = model.correction(*query.inputs, x_live[None])[0].cpu().numpy()  # [n_groups]
        bonus = self.member[query.candidates] @ offsets
        return np.argsort(-(query.scores + self.scale * bonus), kind="stable")[:n]

    def observe(self, served_items):
        self.exposure += self.member[served_items[: self.context.exposure_k]].sum(axis=0)
```

```toml
# grid.toml: the same file for every run
[[rerankers]]
reranker = "my_project.rerank.ExposureHeadReranker"
name = "head"
params = { scale = [0.5, 1.0, 2.0] }
```

`model.correction` is the head of your own model; `query.inputs` are exactly what `encode_query` /
`forward` received for that query, so `model.score_matrix(model.encode_query(*query.inputs), items)`
reproduces `query.scores` on a factorised model.

`rerank` returns **positions** into `query.candidates`, without repeats. Constructor arguments are the
`--reranker-params`, and `describe()` records them in the protocol, so keep them JSON-serialisable.

!!! note "Which models `predict --reranker` supports"
    `mars-rec predict --reranker` re-ranks the model's top `--rerank-depth` items per row. Like
    `predict` itself, it needs a model that ranks the catalogue: one that scores the item vocabulary
    (`ce`), or a point-wise model with [factorised scoring](models.md#factorised-scoring). Rows are
    replayed in timestamp order when the input has the project's timestamp column, else in file order.
