# MovieLens 100K: slate ranking

**Demonstrates:** **Slate-based negatives**: every row has a candidate slate (`available_items`), and `InteractionsWithNegativeItemGenerationByAvailableItemsDataset` samples negatives from it instead of the full catalogue. It also uses a 19-dim genre vector as a `metadata_columns` feature.

## Dataset

[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) with synthetic per-row slates made of 1 positive and 49 random items. This mirrors the "leave-one-out + N random negatives" benchmark protocol.

## Model

`ML100KSlateRanker` is a two-tower model: a user-id embedding on one side and (item-id embedding ⊕ genre vector) on the other, scored by dot product. Items seen rarely can rely on their genre, and frequent items on their id embedding.

## Run it

=== "Script"

    ```bash
    PYTHONPATH=src:. python examples/movielens100k_slate/run_training.py
    ```

=== "CLI"

    ```bash
    mars-rec run supervised \
      --project examples.movielens100k_slate.config.movielens100k_slate \
      --recommender-module-class examples.movielens100k_slate.model.ML100KSlateRanker \
      --recommender-extra-params '{"n_factors": 32, "genre_dim": 19, "hidden_size": 64}' \
      --epochs 10 --batch-size 256 --loss-function bce_logits --negative-proportion 0.9 \
      --monitor-metric val_ndcg@10 --monitor-mode max --ranking-metrics --device cpu
    ```

## Results

Mean ± standard deviation over 3 seeds (42, 1, 2), with the same queries and candidates for the model
and the most-popular baseline:

| | Test ndcg@10 | Validation ndcg@10 (best epoch) | Test coverage@10 |
|---|---|---|---|
| `ML100KSlateRanker` | 0.371 ± 0.014 | 0.408 ± 0.014 | 0.47 |
| Most-popular baseline | 0.397 | 0.413 | 0.45 |

The model roughly matches popularity on validation, but does not beat it, and it recommends a
slightly wider catalogue. **Popularity is strong by construction here.** Each slate is the relevant item
plus items drawn uniformly from the whole catalogue. The relevant items have a median popularity of 82
users, against 8 for the random slate items, so popularity alone separates them with an AUC of 0.82.
On a slate that is drawn this way, beating popularity takes a model that ranks well among popular
items, not just against the long tail.

Two settings in `run_training.py` matter, and both were chosen on the validation split:

- **`negative_proportion=0.9`** samples nine negatives per positive. With `0.5` (one negative per
  positive), validation ndcg@10 is 0.394 instead of 0.410.
- **`monitor_metric="val_ndcg@10"`** keeps the epoch with the best validation ranking. `val_loss`
  scores the sampled negatives row by row and does not follow ranking quality. See
  [Selecting epochs by ranking quality](../concepts/evaluation.md#selecting-epochs-by-ranking-quality).

## Source

The snippets below are included from the repository, so they always match the code.

??? example "`examples/movielens100k_slate/config.py`"

    ```python
    --8<-- "examples/movielens100k_slate/config.py"
    ```

??? example "`examples/movielens100k_slate/model.py`"

    ```python
    --8<-- "examples/movielens100k_slate/model.py"
    ```

??? example "`examples/movielens100k_slate/run_training.py`"

    ```python
    --8<-- "examples/movielens100k_slate/run_training.py"
    ```

## Things to notice

- This is the smallest and fastest example, and the one used in the [Quickstart](../getting-started/quickstart.md) and the end-to-end smoke test.
- The slate logic lives entirely in the dataset class. The model scores positives and negatives the same way.
