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
| `mse` | `[batch_size]` | One score per row |
| `dummy` | `[batch_size]` scores in `eval()` mode | The model computes its own loss: see [Self-loss models](#self-loss-models) |
| `bpr`, `ranknet`, `lambdarank` | `[batch_size]` | Raw logits. Pairwise / listwise ranking on per-row scores. Per-user only with `negative_pairing="paired"`: see [Pairwise losses](#pairwise-losses-and-paired-negatives) |
| `ce`, `nll` | `[batch_size, n_items]` | Scores over the item vocabulary (next-item models) |
| `infonce`, `cosine_similarity`, `hardneg_infonce` | embeddings | Use with `EmbeddingRecommenderLightningModule` |

!!! warning "Shape mismatches"
    If your last layer returns `[batch_size, 1]`, add `.squeeze(-1)`. For `ce`, return the
    `[batch_size, n_items]` logits **without** squeezing. A `[batch_size, 1]` output is not always an
    error: with `mse` it broadcasts against the `[batch_size]` target into a `[batch_size, batch_size]`
    loss and trains on the wrong objective.

## Pairwise losses and paired negatives

`bpr`, `ranknet` and `lambdarank` compare the score of a positive with the scores of negatives. With
the default negative layout (`negative_pairing="random"`), a negative-sampling dataset builds each
negative on a **random interaction row**, and the losses pair a positive with negatives drawn from the
whole batch. A pair therefore compares `s(u, i+)` with `s(u', j-)` for another user `u'`, which is not
BPR (Rendle et al., 2009) and does not optimise each user's ranking. Training logs a warning when that
happens.

Set `negative_pairing="paired"` to get per-user pairs:

```bash
mars-rec run supervised ... --loss-function bpr --negative-pairing paired --negatives-per-positive 4
```

- Each interaction becomes a group of `1 + negatives_per_positive` rows: the positive, then negatives
  built on **the same row** (same user and context features, item chosen by the sampler). Every sampler
  works this way, including DNS, popularity and `GroupFairNegativeSampler`.
- Batches hold whole groups: shuffling permutes groups, and `batch_size` is rounded down to a
  multiple of the group size.
- `bpr` and `ranknet` average `−log σ(s+ − s−)` over each positive's own negatives. `lambdarank`
  treats each group as one list (ranks and ΔNDCG within the group).
- `negative_proportion` is not used by the paired layout. Validation batches are paired too, so
  `val_loss` is the same per-user objective.

Both parameters are left out of the `task_id` at their defaults.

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

## Self-loss models

Some objectives need more than the per-row score and the target: pairwise BPR against the model's own
sampled negatives, sampled softmax, adversarial or regularisation terms. Implement them in a
`compute_loss(inputs, targets)` method and train with `loss_function="dummy"`:

```python
class MyBPR(RecommenderModule):
    def forward(self, user_ids, item_ids):            # scores, in every mode
        return (self.user_emb(user_ids) * self.item_emb(item_ids)).sum(-1)

    def compute_loss(self, inputs, targets):           # scalar or one value per row
        user_ids, item_ids = inputs
        neg = torch.randint(3, self._n_items, item_ids.shape, device=item_ids.device)
        per_row = -F.logsigmoid(self(user_ids, item_ids) - self(user_ids, neg))
        weight = (targets > 0).float()                 # positives only
        return (per_row * weight).sum() / weight.sum().clamp(min=1)
```

`inputs` is the tuple of input tensors in `forward()` order and `targets` the label tensor. A per-row
result is averaged. When the method exists it is the loss for both training and validation, so
`val_loss` measures the same objective on the validation split and can select epochs. If
`loss_function` is not `dummy`, the configured loss is not used and a warning says so. `forward()`
still returns scores. It is what the metrics, ranking evaluation and inference use.

Validation calls `compute_loss` under `no_grad`, with the `random`, numpy and torch generators seeded
from the run's `seed` and the batch index and restored afterwards. Sampled negatives are therefore the
same every epoch, so `val_loss` is comparable across epochs, and validation does not change the
training draws.

!!! warning "`dummy` without `compute_loss`"
    The older pattern returns the loss from `forward()` in training mode and scores in `eval()` mode.
    It has no validation loss: Lightning validates in `eval()` mode, so the "loss" would be the mean
    score. `val_loss` is therefore not logged for such models, and training refuses to start when
    `monitor_metric` (or a `reduce_on_plateau` scheduler's `monitor`) is `val_loss`, the default. Add
    `compute_loss`, select epochs by validation ranking (`monitor_metric="val_ndcg@10"`,
    `monitor_mode="max"`), or monitor the training `loss`.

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
- The training step (loss, auxiliary loss, metrics) fails, or the loss is not a scalar. A model with
  `compute_loss` also runs a validation step.
- The model implements `encode_query` / `score_matrix` and their scores differ from `forward()`.
- `loss_function="dummy"`, the model has no `compute_loss`, and epochs are selected by `val_loss`.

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
