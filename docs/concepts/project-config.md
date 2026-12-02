# ProjectConfig & columns

[`ProjectConfig`][mars_rec.meta_config.ProjectConfig] is the **central contract** of a project.
It declares which columns exist, how each one is typed and indexed, which Luigi task prepares the
data and which PyTorch `Dataset` wraps it at training time. When you start a new project, write the
`ProjectConfig` first.

```python
from mars_rec.data.dataset import InteractionsWithNegativeItemGenerationDataset
from mars_rec.meta_config import Column, IOType, ProjectConfig, RecommenderType
from examples.movielens.data import BASE_DIR, PrepareMovieLensDataFrame

movielens = ProjectConfig(
    base_dir=BASE_DIR,
    prepare_data_frames_task=PrepareMovieLensDataFrame,
    dataset_class=InteractionsWithNegativeItemGenerationDataset,
    user_column=Column("user_id", IOType.INDEXABLE),
    item_column=Column("movie_id", IOType.INDEXABLE),
    other_input_columns=[
        Column("gender_encoded", IOType.NUMBER),
        Column("age_encoded", IOType.NUMBER),
        Column("occupation_norm", IOType.NUMBER),
    ],
    output_column=Column("label", IOType.NUMBER),
    available_items_column_name=None,
    recommender_type=RecommenderType.USER_BASED_COLLABORATIVE_FILTERING,
)
```

The training task receives the instance by its import path: `--project examples.movielens.config.movielens`.

## Main fields

| Field | Description |
|---|---|
| `base_dir` | Root directory for the project's data artifacts |
| `prepare_data_frames_task` | A [`BasePrepareDataFrames`][mars_rec.data.task.BasePrepareDataFrames] subclass that writes train/val/test CSVs |
| `dataset_class` | The PyTorch `Dataset` used at training time (see [below](#dataset-classes)) |
| `user_column` | `INDEXABLE` column for the *querying entity*. It can be a session (see `examples/online_retail`) |
| `item_column` | `INDEXABLE` column for the candidate / positive item |
| `other_input_columns` | Extra features passed to `forward()` after user and item, **in declaration order** |
| `output_column` | The label (usually `NUMBER`, 0/1 implicit feedback) |
| `metadata_columns` | Per-item features stored once in a metadata CSV and looked up by item index (e.g. text embeddings) |
| `available_items_column_name` | Per-row candidate slate column (default `None`: no slate). When set, slate-based negative sampling reads it and the [ranking evaluation](evaluation.md) ranks the slate instead of the full catalog |
| `recommender_type` | Informational tag ([`RecommenderType`][mars_rec.meta_config.RecommenderType]) |
| `candidate_provider_factory` | Optional dynamic candidate pool for eval / inference (see [`mars_rec.filtering`](../reference/api/filtering.md)) |

For every field, including the less common ones, see the
[API reference](../reference/api/meta_config.md).

## `Column` and `IOType`

A [`Column`][mars_rec.meta_config.Column] is a name plus an [`IOType`][mars_rec.meta_config.IOType]:

| `IOType` | Materialised as | Typical use |
|---|---|---|
| `INDEXABLE` | `int64` index | user id, item id, any categorical value. Feeds an `nn.Embedding` |
| `NUMBER` | `float32` | numeric features, labels |
| `INDEXABLE_ARRAY` | list of `int64` indices | history of item ids (sequence models) |
| `FLOAT_ARRAY` | `float32` vector | precomputed text / image embeddings |
| `INT_ARRAY` | `int64` vector | fixed-size integer features |
| `SEQUENCE` | `int64` vector | alias of `INT_ARRAY` reserved for sequential inputs |

### Sharing a vocabulary: `same_index_as`

A history column must use the **same integer ids** as the item column so both can share one
embedding table:

```python
Column("history_artist_ids", IOType.INDEXABLE_ARRAY, same_index_as="artist_id")
```

## Dataset classes

`dataset_class` controls how training samples (and negatives) are produced.

### Negative samplers

Every negative-sampling dataset shares one loop. It takes a context row (a real interaction),
swaps its item for a negative, re-reads that item's metadata columns and candidate features, and
labels the row `0`. Only *which item* differs between strategies, and that choice is made by a
[`NegativeSampler`][mars_rec.data.negative_sampling.NegativeSampler]. Pick one with
`InteractionsWithNegativeSamplingDataset`:

```python
from mars_rec.data.dataset import InteractionsWithNegativeSamplingDataset
from mars_rec.data.negative_sampling import (
    MixtureNegativeSampler, PopularityNegativeSampler, TimeAwareNegativeSampler, UniformNegativeSampler,
)

ProjectConfig(
    ...,
    dataset_class=InteractionsWithNegativeSamplingDataset,
    dataset_extra_params={
        "sampler": MixtureNegativeSampler([
            (UniformNegativeSampler(), 0.3),
            (PopularityNegativeSampler(smoothing_factor=0.75), 0.5),
            (TimeAwareNegativeSampler(), 0.2),
        ]),
    },
)
```

| Sampler | Negatives | Shortcut dataset class |
|---|---|---|
| `UniformNegativeSampler` | Uniformly sampled from the full catalogue | `InteractionsWithNegativeItemGenerationDataset` |
| `AvailableItemsNegativeSampler` | Sampled from the per-row slate (`available_items_column_name`) | `InteractionsWithNegativeItemGenerationByAvailableItemsDataset` |
| `PopularityNegativeSampler` | Sampled proportionally to item popularity | `InteractionsWithPopularityBasedNegativeSamplingDataset` |
| `TimeAwareNegativeSampler` | Only items that already existed at interaction time | `InteractionsWithTimeAwareNegativeSamplingDataset` |
| `CurriculumNegativeSampler` | Uniform at first, popularity-weighted as the epochs advance | `InteractionsWithCurriculumNegativeSamplingDataset` |
| `HardNegativeColumnSampler` | Pre-computed hard negatives stored in a column (random fallback) | `InteractionsWithHardNegativeMiningDataset` |
| `EmbeddingNeighborNegativeSampler` | Pre-computed top-K nearest-neighbour table | `InteractionsWithEmbeddingHardNegativeDataset` |
| `CandidateProviderNegativeSampler` | The project's `CandidateProvider` eligible pool | `InteractionsWithCandidateProviderNegativeDataset` |
| `DynamicNegativeSampler` | Dynamic negative sampling (DNS): highest-scoring of K candidates under the current model | `InteractionsWithDynamicNegativeMiningDataset` |
| `CandidateProviderDynamicNegativeSampler` | DNS over candidates drawn from a `CandidateProvider` pool | `InteractionsWithDynamicNegativeMiningCandidateProviderDataset` |
| `MixedDynamicUniformNegativeSampler` | Per-slot mix of uniform and DNS negatives | `InteractionsWithMixedDnsUniformDataset` |
| `MixedHardNegativeSampler` | Neighbours / popularity / uniform with per-source ratios | `InteractionsWithMixedHardNegativeDataset` |
| `GroupFairNegativeSampler` | FairNeg: item groups sampled less as negatives when the model serves them worse, mixed with model-scored hard negatives (see [below](#group-fair-negative-sampling-fairneg)) | `InteractionsWithGroupFairNegativeSamplingDataset` |
| `MixtureNegativeSampler` | Any samplers, each slot drawn from one by weight | — |

The shortcut classes keep their constructor arguments, which go in `dataset_extra_params` as before.
Each dataset (train, validation, test) works on its own copy of the sampler. The training task
gives DNS samplers the live model (`DynamicNegativeMiningCallback`) and tells every sampler the
current epoch (`NegativeSamplerEpochCallback`). Samplers that adapt to the training loss get every
training step's per-row losses (`NegativeSamplerFeedbackCallback`, see below). To write your own
strategy, subclass `NegativeSampler` (see
[Extending](../guides/extending.md#adding-a-negative-sampling-strategy)).

#### Group-fair negative sampling (FairNeg)

[`GroupFairNegativeSampler`][mars_rec.data.negative_sampling.GroupFairNegativeSampler] implements
FairNeg (Chen et al., *Fairly Adaptive Negative Sampling for Recommendations*, WWW 2023). Items belong
to groups through a column of the interactions (genre, provider, popularity tier, ...). The sampler
keeps a sampling distribution `p` over the groups and adapts it during training. A group whose positive
interactions have a higher training loss is one the model serves worse, so it becomes **less** likely
to fill a negative slot and the model stops pushing its items down as often:

```text
L_g  = moving average of the loss of group g's positive rows   (momentum gamma)
v    = gamma * v + alpha * (L - mean(L))                       every update_every steps
p    = normalise(max(p - v, min_prob))
```

Each negative slot draws a corpus of `corpus_size` uniform candidates. It never draws the slot's
positive or a reserved index. It then picks one with
`P(i) = beta * fair(i) + (1 - beta) * hard(i)`, where:

- `fair(i) ∝ p_g(i) / (|g(i)| + 1)`;
- `hard(i)` is the softmax of the live model's score over the corpus (divided by `temperature`), as in
  DNS.

`beta=1` uses the fair part only and does not need the model.

```python
ProjectConfig(
    ...,
    dataset_class=InteractionsWithGroupFairNegativeSamplingDataset,
    dataset_extra_params={"group_column": "genre", "beta": 0.5, "alpha": 0.1},
)
# or, combined with other strategies:
dataset_extra_params={"sampler": MixtureNegativeSampler([
    (GroupFairNegativeSampler("genre", beta=0.5), 0.7),
    (UniformNegativeSampler(), 0.3),
])}
```

The group column is read from the split files along with the `ProjectConfig` columns; samplers
declare such columns with `required_columns()`. The first value seen for an item is its group, and
items without one share an extra `<none>` group.

The feedback channel is generic. A sampler with `wants_feedback = True` gets
`observe(item_idx, per_row_loss, is_negative)` after every training step, from
`NegativeSamplerFeedbackCallback`. The per-row losses are computed once, with `reduction="none"`.
Only point-wise losses (`bce`, `bce_logits`, `mse`, `focal_loss`, ...) give per-row values;
pairwise / listwise losses give no feedback, and a warning says so. The sampler state lives in the
main process, so training refuses `generator_workers > 0` for such samplers. Data-loader workers
would sample from copies that never see the feedback.

### Other dataset classes

The other bundled classes live in [`mars_rec.data.dataset`](../reference/api/data.md):

| Class | Negatives |
|---|---|
| `InteractionsDataset` | None. Rows are used as-is (explicit labels) |
| `InteractionsWithInBatchNegativesDataset` | Positives of other rows in the same batch, as an auxiliary output for the loss |

The amount of negative sampling is set at training time with `--negative-proportion`.

### Item-dependent features for candidates

A negative sample is a positive row with the item id swapped, and the ranking evaluation scores
the same row against many candidate items. Any input column that describes *the item*
(its category, price, popularity...) must then describe the new item. Otherwise it still holds
the original item's value, and the model learns to spot the mismatch instead of learning to rank.

Two optional entries of `dataset_extra_params` handle this:

| Key | Value | Effect |
|---|---|---|
| `candidate_feature_lookup` | `dict`, or a callable `() -> dict` / `(index_mapping) -> dict` | **Direct lookups.** Each key that is also an input column (other than the item column) is replaced by `values[candidate_idx]`, where `values` is an array (or a list of lists, for array columns) indexed by item index. Keys starting with `_` are private data for the hook and never touch a column. |
| `candidate_feature_fn` | `(columns, candidate_idx, lookup) -> dict` | **Computed features.** `columns` maps each input column name to its batch array, with the direct lookups already applied. The hook returns `{column_name: new_batch_values}`; values are cast to each column's `IOType`. |

```python
def category_in_history(columns, candidate_idx, lookup):
    hist = columns["hist_categories"]            # [B, L]
    cand = columns["category"]                   # candidate's category (direct lookup)
    valid = hist != lookup["_category_pad"]
    return {"category_in_history": ((hist == cand[:, None]) & valid).sum(axis=1)}


my_project = ProjectConfig(
    ...,
    dataset_extra_params={
        "candidate_feature_lookup": lambda index_mapping: {
            "category": category_by_item_idx,    # np.ndarray, indexed by item idx
            "_category_pad": 0,
        },
        "candidate_feature_fn": category_in_history,
    },
)
```

The same code ([`mars_rec.data.candidate_features`](../reference/api/data.md#mars_rec.data.candidate_features))
runs in every negative sampler, in the training-time ranking evaluation and in
`score_candidates_bce` at inference, so the three cannot drift apart. At inference, passing
`candidate_feature_overrides` replaces this default.

!!! warning "Migrating from earlier versions"
    Earlier versions recomputed a fixed set of derived columns implicitly from `_`-prefixed lookup
    keys. That logic was specific to one project and has been removed: move those computations into
    a `candidate_feature_fn`. A lookup with `_`-prefixed keys and no hook now emits a `UserWarning`.
    Direct lookups now apply to **every** lookup key that names an input column, not only to a fixed
    list of names, and an invalid lookup (not a dict or callable) raises `TypeError` instead of
    being ignored in the evaluation path.
