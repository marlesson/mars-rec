# Models

Every model inherits from [`RecommenderModule`][mars_rec.model.abstract.RecommenderModule], which
is an `nn.Module` constructed with the project config and the index mapping:

```python
import torch
import torch.nn as nn
from mars_rec.model.abstract import RecommenderModule


class MyModel(RecommenderModule):
    def __init__(self, project_config, index_mapping, n_factors: int = 32):
        super().__init__(project_config, index_mapping)
        self.user_emb = nn.Embedding(self._n_users, n_factors)
        self.item_emb = nn.Embedding(self._n_items, n_factors)
        self.fc = nn.Linear(n_factors * 2 + 1, 1)  # +1 for "price"

    def forward(self, user_ids, item_ids, price):
        u = self.user_emb(user_ids)
        i = self.item_emb(item_ids)
        x = torch.cat([u, i, price.unsqueeze(1)], dim=1)
        return self.fc(x).squeeze(-1)  # [batch_size]
```

Keyword arguments after `index_mapping` (here `n_factors`) come from `--recommender-extra-params`
as JSON: `--recommender-extra-params '{"n_factors": 64}'`.

## What the base class gives you

| Attribute | Description |
|---|---|
| `self._n_users` / `self._n_items` | Vocabulary sizes, **including the reserved slots**. Use them directly as `num_embeddings` |
| `self._index_mapping` | `{column: {raw_value: index}}` |
| `self._project_config` | The project's `ProjectConfig` |
| `recommendation_score(*args)` | Score used for ranking. Defaults to `forward()`; override it for multi-task models |

## `forward()` argument order

`forward()` receives **one positional tensor per input column**, in the order of
[`ProjectConfig.input_columns`][mars_rec.meta_config.ProjectConfig.input_columns]:

1. `user_column` (unless `user_is_input=False`);
2. `item_column` (unless `item_is_input=False`);
3. every entry of `other_input_columns`;
4. every entry of `metadata_columns` (only when the item is an input).

```python
# ProjectConfig:
#   user_column         = Column("user_id", IOType.INDEXABLE)
#   item_column         = Column("item_id", IOType.INDEXABLE)
#   other_input_columns = [Column("price", IOType.NUMBER)]
def forward(self, user_ids, item_ids, price): ...
```

Models that must handle a variable number of columns can accept `*features`.

## `forward()` output shape

The expected output depends on the loss function:

| Loss | Output shape | Notes |
|---|---|---|
| `bce`, `implicit_feedback_bce` | `[batch_size]` | Probabilities: apply `sigmoid` in the model |
| `bce_logits`, `bce_logits_smooth`, `focal_loss` | `[batch_size]` | Raw logits (metrics receive `sigmoid(score)`) |
| `mse`, `dummy` | `[batch_size]` | One score per row |
| `bpr`, `ranknet`, `lambdarank` | `[batch_size]` | Raw logits. Pairwise / listwise ranking on per-row scores |
| `ce`, `nll` | `[batch_size, n_items]` | Scores over the item vocabulary (next-item models) |
| `infonce`, `cosine_similarity`, `hardneg_infonce` | embeddings | Use with `EmbeddingRecommenderLightningModule` |

!!! warning "Shape mismatches"
    If your last layer returns `[batch_size, 1]`, add `.squeeze(-1)`. For `ce`, return the
    `[batch_size, n_items]` logits **without** squeezing. A `[batch_size, 1]` output is not always an
    error: with `mse` it broadcasts against the `[batch_size]` target into a `[batch_size, batch_size]`
    loss and trains on the wrong objective.

## Factorised scoring

Ranking the catalogue for a point-wise model means scoring every (query, item) pair. By default each
pair is a row through `forward()`, so the user / query tower runs once per item. When the score splits
into a query part and an item part, as in matrix factorisation, two-tower or dot-product NCF models,
implement two optional methods and ranking encodes each query once:

```python
def encode_query(self, user_ids, item_ids):             # same inputs as forward(); ignore the item
    return torch.cat([self.user_emb(user_ids), self.user_bias(user_ids) + self.global_bias], dim=-1)

def score_matrix(self, query, items):                    # [B, ...] x [n_items] → [B, n_items]
    user_vec, user_bias = query[:, :-1], query[:, -1:]
    return user_vec @ self.item_emb(items).T + user_bias + self.item_bias(items).squeeze(-1)
```

`score_matrix(encode_query(x), items)[b, j]` must equal `forward()` on row `b` with its item replaced
by `items[j]`. It must use the same sigmoid convention as `forward()`, and match `recommendation_score`
when the model defines one. It does not have to be bilinear: `q @ V.T + b + adapter(q)[group(i)]` is
fine. The contract check verifies the equality on training rows before the first epoch. It also scores
rows against items other than their own, so an `encode_query` that reads the item column fails. Every
item-dependent signal must come from the item index. Projects that rewrite item features per candidate
fall back to the expanded rows. `examples/synthetic/model.py` is the reference implementation. See
[How candidates are scored](evaluation.md#how-candidates-are-scored) for the dispatch rules.

## Contract check before training

Before the first epoch, training runs
[`validate_model_contract`][mars_rec.model.contract.validate_model_contract] on 8 training rows. It
raises [`ModelContractError`][mars_rec.model.contract.ModelContractError] when:

- `forward()` does not accept the number of inputs the dataset yields. The message lists the input
  columns in order.
- The forward pass fails. The message lists each input's column, shape and dtype.
- The output shape does not fit the loss: exactly `[batch_size]` for `bce`, `bce_logits`,
  `bce_logits_smooth`, `mse` and `implicit_feedback_bce`, and `[batch_size, C]` for `ce` and `nll`, with
  `C` above every target index.
- The training step (loss, auxiliary loss, metrics) fails, or the loss is not a scalar.
- The model implements `encode_query` / `score_matrix` and their scores differ from `forward()`.

Other losses (ranking, embedding, custom) are checked through the training step only. The check runs
in `eval()` mode without gradients and restores every random generator, so training gives exactly the
same results with or without it. Override `SupervisedModelTraining.validate_model` to customise it.

## Sequence models

For next-item prediction:

1. Declare the history as `Column(..., IOType.INDEXABLE_ARRAY, same_index_as=<item column>)`.
2. Accept `*features` in `forward()` and embed the history with the item embedding.
3. Either score the target item (`[batch_size]`, BCE-style), or return logits over the vocabulary
   (`[batch_size, n_items]`) and train with `--loss-function ce`.

See [Last.fm (sequential)](../tutorials/lastfm.md) and
[Online Retail (session-based)](../tutorials/online-retail.md).
