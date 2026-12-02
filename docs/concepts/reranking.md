# Re-ranking

A **reranker** reorders the model's top candidates after scoring. Typical uses are diversity
(spread genres or embeddings over the list), calibration, and exposure fairness (give item groups a
target share of the exposure over many requests). Rerankers run in two places:

- `mars-rec evaluate --reranker …` evaluates the re-ranked lists with the full
  [ranking protocol](evaluation.md) and writes them to their own `eval/<name>/` directory;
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

## Kinds of rerankers

| Kind | Flag | Replay |
|---|---|---|
| Stateless | (default) | Each query on its own. |
| Stateful | `stateful = True` | Queries are replayed in stream order: by the project's `timestamp_column_name` when the evaluated rows have it, else in query order. After every served list, `observe(served_items)` is called, so the state shapes the next list. |
| Batch | `batch = True` | `rerank_batch` re-ranks blocks of `--rerank-block-size` queries jointly, in stream order. The last block holds the remainder. |

`reset(context)` is called before every evaluation, so state never leaks from one evaluation into the
next. The [`RerankContext`][mars_rec.reranking.RerankContext] holds:

- `item_attributes`: `{column: values}` with `values[item_idx]` the item's value, for the columns the
  reranker lists in `required_item_columns()`. They are read from the run's split CSVs (and the
  metadata CSV) next to the item column, so they do not need to be model inputs. String values that
  hold a list (`"[0.1, 0.2]"`) are parsed as vectors;
- `rng`: a `numpy.random.Generator` seeded with the run's `seed`, so random rerankers are
  reproducible;
- `n_items` and `catalog`.

## Built-in rerankers

| Class | Parameters | What it does |
|---|---|---|
| [`IdentityReranker`][mars_rec.reranking.IdentityReranker] | — | Keeps the model's order (a sanity check). |
| [`MMRReranker`][mars_rec.reranking.MMRReranker] | `similarity_column`, `lambda_=0.7` | Maximal marginal relevance: greedily picks `λ·rel − (1−λ)·max sim` to the items already picked. Cosine similarity for vector columns, equality for categorical ones. |
| [`ExposureControllerReranker`][mars_rec.reranking.ExposureControllerReranker] | `group_column`, `target="uniform"`, `strength=1.0` | Stateful, FairCo-style proportional controller: boosts groups whose share of the served exposure (DCG weights) is below `target` (`uniform`, `catalog` or `{group: weight}`). |

`rel` is the model score min-max normalised within the query.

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

`rerank` returns **positions** into `query.candidates`, without repeats. Constructor arguments are the
`--reranker-params`, and `describe()` records them in the protocol, so keep them JSON-serialisable.

!!! note "Which models `predict --reranker` supports"
    `mars-rec predict --reranker` re-ranks the model's top `--rerank-depth` items per row. Like
    `predict` itself, it needs a model that ranks the catalogue: one that scores the item vocabulary
    (`ce`), or a point-wise model with [factorised scoring](models.md#factorised-scoring). Rows are
    replayed in timestamp order when the input has the project's timestamp column, else in file order.
