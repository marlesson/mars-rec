# Extending the framework

!!! note "Framework vs. application code"
    Contributions to `src/mars_rec/` must stay **domain-agnostic**: no hard-coded column names,
    dataset names or competition-specific logic. Custom models and data tasks live in your own
    project, which you reference by dotted path.

## Adding a model or dataset

You do not need to change the framework. Write a `RecommenderModule` subclass and a
`BasePrepareDataFrames` subclass in your project. See [Your first project](../tutorials/custom-project.md).

## Adding a loss function

1. Implement it in [`mars_rec/torch/loss.py`](../reference/api/torch.md#mars_rec.torch.loss). It must
   accept `(input, target)` and return a scalar.
2. Register it in `TORCH_LOSS_FUNCTIONS` in `mars_rec/simulation/training.py`.
3. If it consumes **logits**, also add it to `_LOGIT_LOSSES` in `mars_rec/torch/lightning_module.py`.
   Metrics that expect probabilities then receive `sigmoid(score)`.

```python
class MyLoss(nn.Module):
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ...
```

## Adding a metric

1. Implement `fn(y_pred, y_true) -> torch.Tensor` in
   [`mars_rec/torch/metrics.py`](../reference/api/torch.md#mars_rec.torch.metrics).
2. Add it to `METRIC_REGISTRY` in the same file. The registry key is the name you pass in
   `metrics` (for example `"ndcg@10"`).

These metrics are computed per batch during training. Offline top-k ranking metrics belong in
[`mars_rec.evaluation.compute_ranking_metrics`][mars_rec.evaluation.compute_ranking_metrics] (see
[Ranking evaluation](../concepts/evaluation.md)).

## Adding an optimizer or LR scheduler

1. Implement or import it (custom optimizers live in `mars_rec/torch/optimizer.py`).
2. Register it in `TORCH_OPTIMIZERS` (or `TORCH_LR_SCHEDULERS`) in `mars_rec/simulation/training.py`.

## Adding a negative-sampling strategy

Subclass [`NegativeSampler`][mars_rec.data.negative_sampling.NegativeSampler]. Read what the strategy
needs in `setup`, and return one item index per negative slot from `sample`:

```python
import numpy as np
from mars_rec.data.negative_sampling import NegativeSampler


class SameCategoryNegativeSampler(NegativeSampler):
    """Negatives from the positive item's category (hard, but still a different item)."""

    def setup(self, data_frame):
        self.category_of = ...      # item idx -> category, from data_frame or your metadata
        self.items_by_category = ...

    def sample(self, context_rows, original_items, negative_input):
        out = []
        for item in original_items:
            pool = self.items_by_category[self.category_of[item]]
            out.append(self.dataset._random_negative(item) if len(pool) < 2 else np.random.choice(pool[pool != item]))
        return np.asarray(out, dtype=np.int64)
```

Then use `dataset_class=InteractionsWithNegativeSamplingDataset` with
`dataset_extra_params={"sampler": SameCategoryNegativeSampler()}`, alone or inside a
`MixtureNegativeSampler`. The dataset handles the rest: context rows, metadata and candidate-feature
lookup for the new items, labels and the epoch length. `self.dataset` exposes helpers such as
`_random_negative(s)`, `_negative_item_pool` and `_restrict_to_pool`. Set `needs_model = True` to
receive the live model in `set_model`, and implement `set_epoch` to follow the epochs. Set
`wants_feedback = True` to receive each training step's per-row losses in `observe(item_idx,
per_row_loss, is_negative)` (point-wise losses, `generator_workers=0`), and list any extra column of
the split files the sampler reads in `required_columns()`. Draw random
numbers with `np.random` / `random`, which training seeds, so runs stay reproducible.

## Adding a dataset class

Subclass [`InteractionsDataset`][mars_rec.data.dataset.InteractionsDataset] to change how samples are
produced in other ways, then reference it from `ProjectConfig.dataset_class`. A generic class can go in
`mars_rec/data/dataset.py`. A project-specific one belongs in your project.

## Before opening a PR

```bash
make format && make lint && make test
make docs          # strict docs build, which also catches broken API references
```

See [Contributing](../contributing.md) for the full workflow.
