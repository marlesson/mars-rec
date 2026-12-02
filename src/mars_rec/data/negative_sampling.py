"""Negative samplers: *which item* fills each negative slot of a training batch.

A negative-sampling dataset
(:class:`~mars_rec.data.dataset.InteractionsWithNegativeSamplingDataset`)
extends every epoch with negative rows. For each one it takes a *context
row* (a real interaction), swaps its item for a negative item, re-reads
the item's metadata and candidate features, and labels it ``0``. That
loop is the same for every strategy and lives in the dataset; a
:class:`NegativeSampler` only decides the new items.

Pick a strategy with ``ProjectConfig.dataset_extra_params``::

    ProjectConfig(
        ...,
        dataset_class=InteractionsWithNegativeSamplingDataset,
        dataset_extra_params={"sampler": PopularityNegativeSampler(smoothing_factor=0.75)},
    )

or with one of the ``InteractionsWith...Dataset`` shortcuts, which bind a
sampler and keep their historical constructor arguments. Combine
strategies with :class:`MixtureNegativeSampler`.

Each dataset deep-copies the sampler it receives, so the train, validation
and test datasets never share sampler state (DNS step counters, the model).

Writing a sampler: subclass :class:`NegativeSampler`, read what you need
from the data in :meth:`~NegativeSampler.setup`, and return one item
index per slot from :meth:`~NegativeSampler.sample`. ``self.dataset``
gives access to the dataset's helpers (``_random_negative(s)``,
``_negative_item_pool``, ``_restrict_to_pool``, ``_max_item_idx``, ...).
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from mars_rec.utils.index_mapping import map_array, real_indices

logger = logging.getLogger(__name__)


# =============================================================================
# Sampling helpers
# =============================================================================


def _rand_int_except(low: int, high: int, exception: int) -> int:
    if high - low <= 1:
        return low
    while True:
        number = np.random.randint(low, high)
        if number != exception:
            return number


def _choose_except(values: list, exception: Any) -> int:
    filtered = [v for v in values if v != exception]
    if not filtered:
        return values[0] if values else exception
    return random.choice(filtered)


def _choose_from_pool_except(pool: np.ndarray, exception: int) -> int:
    """Uniform draw from ``pool`` that avoids ``exception`` when possible.

    Degenerate pools mirror :func:`_rand_int_except`: an empty pool returns
    ``exception`` and a single-item pool returns that item.
    """
    n = len(pool)
    if n == 0:
        return int(exception)
    if n == 1:
        return int(pool[0])
    for _ in range(32):
        pick = int(pool[np.random.randint(0, n)])
        if pick != exception:
            return pick
    others = pool[pool != exception]
    return int(others[np.random.randint(0, len(others))]) if others.size else int(pool[0])


_MAX_REJECTION_ROUNDS = 32


def _choose_from_pool_except_batch(pool: np.ndarray, exceptions: np.ndarray) -> np.ndarray:
    """Vectorised :func:`_choose_from_pool_except`: one uniform draw per entry of ``exceptions``.

    Draws the whole batch at once and redraws only the entries that hit
    their exception (rejection sampling), so each result is uniform over
    ``pool`` minus that entry's exception, as with the scalar version.
    The rare entries still colliding after a few rounds fall back to it.
    """
    exceptions = np.asarray(exceptions, dtype=np.int64).reshape(-1)
    n = len(pool)
    if n == 0:
        return exceptions.copy()
    if n == 1:
        return np.full(len(exceptions), int(pool[0]), dtype=np.int64)
    picks = np.asarray(pool, dtype=np.int64)[np.random.randint(0, n, size=len(exceptions))]
    for _ in range(_MAX_REJECTION_ROUNDS):
        clash = np.flatnonzero(picks == exceptions)
        if clash.size == 0:
            return picks
        picks[clash] = pool[np.random.randint(0, n, size=clash.size)]
    for i in np.flatnonzero(picks == exceptions):
        picks[i] = _choose_from_pool_except(pool, int(exceptions[i]))
    return picks


def _pack_ragged(rows: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Pack per-row integer lists into ``(padded_matrix, lengths)``, or ``None`` if not integer."""
    lengths = np.fromiter((len(r) for r in rows), dtype=np.int64, count=len(rows))
    width = int(lengths.max()) if len(lengths) else 0
    matrix = np.zeros((len(rows), max(width, 1)), dtype=np.int64)
    try:
        for i, r in enumerate(rows):
            if len(r):
                matrix[i, : len(r)] = r
    except (TypeError, ValueError):
        return None
    return matrix, lengths


def _choose_row_except_batch(
    matrix: np.ndarray, lengths: np.ndarray, rows: np.ndarray, exceptions: np.ndarray
) -> np.ndarray:
    """Vectorised :func:`_choose_except` over rows of a padded matrix.

    For each ``rows[i]`` draws uniformly among the first ``lengths[rows[i]]``
    entries of that row that differ from ``exceptions[i]`` (duplicates keep
    their weight, as in the scalar version). Rows with no such entry return
    the row's first value, or the exception when the row is empty.
    """
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    exceptions = np.asarray(exceptions, dtype=np.int64).reshape(-1)
    row_len = lengths[rows]
    picks = exceptions.copy()
    todo = np.flatnonzero(row_len > 0)
    for _ in range(_MAX_REJECTION_ROUNDS):
        if todo.size == 0:
            return picks
        cols = (np.random.random_sample(todo.size) * row_len[todo]).astype(np.int64)
        drawn = matrix[rows[todo], cols]
        ok = drawn != exceptions[todo]
        picks[todo[ok]] = drawn[ok]
        todo = todo[~ok]
    for i in todo:
        values = matrix[rows[i], : row_len[i]].tolist()
        picks[i] = _choose_except(values, int(exceptions[i]))
    return picks


def _choice_except(probs: np.ndarray, exception: int) -> Optional[int]:
    """Draw an index from ``probs`` with ``exception``'s mass removed.

    Returns ``None`` when no other index has positive probability, so the
    caller can fall back instead of resampling forever.
    """
    if 0 <= exception < len(probs) and probs[exception] > 0:
        p = probs.copy()
        p[exception] = 0.0
        total = p.sum()
        if total <= 0:
            return None
        p /= total
    else:
        p = probs
    return int(np.random.choice(len(p), p=p))


def _item_frequencies(
    data_frame: pd.DataFrame, item_column: str, max_item_idx: int, popularity_column: Optional[str] = None
) -> np.ndarray:
    """Per-item weight indexed by item idx: ``popularity_column`` (first value per item) or interaction counts."""
    freq = np.zeros(max_item_idx + 1, dtype=np.float64)
    if popularity_column and popularity_column in data_frame.columns:
        item_pop = data_frame.groupby(item_column)[popularity_column].first()
        for item_idx, pop_score in item_pop.items():
            if 0 <= int(item_idx) <= max_item_idx:
                freq[int(item_idx)] = max(0.0, float(pop_score))
    else:
        for item_idx, count in data_frame[item_column].value_counts().items():
            if 0 <= int(item_idx) <= max_item_idx:
                freq[int(item_idx)] = float(count)
    return freq


def _score_slot_candidates(dataset: Any, model: Any, device: str, cand_items: np.ndarray, slot_input: List[Any]):
    """``[slots, K]`` model scores of each slot's ``K`` candidate items, in the slot's context.

    Every slot's input row is repeated ``K`` times with the item replaced by a
    candidate, whose metadata and candidate features are looked up again.
    """
    import torch as _torch

    n_slots, K = cand_items.shape
    tiled = [np.repeat(col, K, axis=0) if isinstance(col, np.ndarray) and col.ndim >= 1 else col for col in slot_input]
    flat_cand = cand_items.reshape(-1)
    tiled[dataset._item_input_index] = flat_cand
    dataset._relookup_metadata(tiled, flat_cand)
    tiled = dataset._apply_candidate_features(tuple(tiled), flat_cand)
    with _torch.no_grad():
        inputs = [_torch.as_tensor(t).to(device) if isinstance(t, np.ndarray) else t for t in tiled]
        s = model(*inputs)
        if s.dim() > 1:
            s = s.squeeze(-1)
        return s.detach().float().cpu().numpy().reshape(n_slots, K)


def _load_neighbors(
    neighbors_path: str, index_mapping: Dict[str, Dict[Any, int]], item_column: str, max_item_idx: int, top_k: int
) -> Tuple[List[np.ndarray], int, int]:
    """Translate ``{item_uuid: [neighbor_uuid, ...]}`` into per-item-idx neighbour arrays.

    Returns ``(neighbors_by_idx, matched_items, items_in_file)``.
    """
    import pickle as _pickle

    with open(neighbors_path, "rb") as f:
        uuid_to_neighbors: Dict[Any, List[Any]] = _pickle.load(f)

    item_idx_map = index_mapping.get(item_column, {}) or {}
    neighbors_by_idx = [np.empty(0, dtype=np.int64) for _ in range(max_item_idx + 1)]
    matched = 0
    for uuid, neigh_uuids in uuid_to_neighbors.items():
        if uuid not in item_idx_map:
            continue
        src_idx = int(item_idx_map[uuid])
        if not (0 <= src_idx <= max_item_idx):
            continue
        neigh_idx = [
            int(item_idx_map[u]) for u in neigh_uuids[:top_k] if u in item_idx_map and int(item_idx_map[u]) > 1
        ]
        if neigh_idx:
            neighbors_by_idx[src_idx] = np.asarray(neigh_idx, dtype=np.int64)
            matched += 1
    return neighbors_by_idx, matched, len(uuid_to_neighbors)


# =============================================================================
# Sampler interface
# =============================================================================


class NegativeSampler:
    """Chooses the item of every negative slot. See the module docstring.

    Class attributes:

    - ``needs_model``: the sampler scores candidates with the live model, so
      the training loop injects it with :meth:`set_model` (DNS).
    - ``random_context``: negatives reuse randomly drawn interaction rows as
      context. ``False`` maps negative slot ``i`` to row ``i mod n`` instead.
    - ``wants_feedback``: the sampler adapts to the training loss, so the
      training loop calls :meth:`observe` after every training step
      (:class:`~mars_rec.torch.callbacks.NegativeSamplerFeedbackCallback`).
    """

    needs_model: bool = False
    random_context: bool = True
    wants_feedback: bool = False

    def bind(self, dataset: Any, data_frame: pd.DataFrame) -> None:
        """Attach to ``dataset`` and read what the sampler needs from ``data_frame``."""
        self.dataset = dataset
        self.setup(data_frame)

    def setup(self, data_frame: pd.DataFrame) -> None:
        """Precompute from the (indexed) interactions; ``self.dataset`` is available."""

    def context_rows(self, negative_slots: Sequence[int], n: int) -> List[int]:
        """Interaction rows the negatives are built from (their user and context features)."""
        if self.random_context:
            return list(np.random.randint(0, n, size=len(negative_slots)))
        return [index - (index // n) * n for index in negative_slots]

    def sample(self, context_rows: List[int], original_items: np.ndarray, negative_input: List[Any]) -> np.ndarray:
        """One negative item index per slot.

        :param context_rows: Interaction row of each slot.
        :param original_items: Positive item of each slot's row (to avoid).
        :param negative_input: The slots' model inputs, still holding the
            positive items (DNS scores candidates with them).
        """
        raise NotImplementedError

    def set_epoch(self, epoch: int) -> None:
        """Called at the start of every training epoch."""

    def required_columns(self) -> List[str]:
        """Columns of the split files the sampler reads, beyond the ``ProjectConfig`` ones.

        Training reads them into the interactions it passes to :meth:`setup`.
        """
        return []

    def set_model(self, model: Any, device: str = "cpu") -> None:
        """Called with the live model when :attr:`needs_model` is set."""

    def observe(self, item_idx: np.ndarray, per_row_loss: np.ndarray, is_negative: np.ndarray) -> None:
        """Training feedback, called after every training step when :attr:`wants_feedback` is set.

        :param item_idx: Item index of every row of the batch.
        :param per_row_loss: The training loss of every row (before the mean).
        :param is_negative: Whether each row is a negative (label ``<= 0``).
        """


# =============================================================================
# Strategies
# =============================================================================


class UniformNegativeSampler(NegativeSampler):
    """Uniform over the real catalog items, excluding the slot's positive."""

    def sample(self, context_rows, original_items, negative_input):
        return self.dataset._random_negatives(original_items)


class AvailableItemsNegativeSampler(NegativeSampler):
    """Uniform over the row's own slate (``ProjectConfig.available_items_column_name``).

    Negative slot ``i`` reuses row ``i mod n``, so every row's slate is
    sampled in turn (the "leave-one-out + slate" convention of
    ``examples/movielens100k_slate``).
    """

    random_context = False

    def setup(self, data_frame):
        config = self.dataset._project_config
        column = config.available_items_column_name
        assert column and column in data_frame, (
            f"{type(self.dataset).__name__} needs a per-row slate column: set "
            f"ProjectConfig.available_items_column_name (got {column!r}) to a column present in the data."
        )
        self._available_items = (
            data_frame[column]
            .map(functools.partial(map_array, mapping=self.dataset._index_mapping[config.item_column.name]))
            .values
        )

    def _choose_available_negatives(self, rows: np.ndarray, positives: np.ndarray) -> np.ndarray:
        """One negative per row, drawn from that row's available items minus its positive.

        Packs the per-row lists into a padded matrix on first use so a batch
        is sampled with array operations instead of a Python loop per row.
        """
        packed = self.__dict__.get("_available_items_packed")
        if packed is None:
            packed = _pack_ragged(self._available_items) or False
            self._available_items_packed = packed
        if packed is False:  # non-integer items: keep the per-row path
            return np.array([_choose_except(self._available_items[r], p) for r, p in zip(rows, positives)])
        matrix, lengths = packed
        return _choose_row_except_batch(matrix, lengths, rows, positives)

    def sample(self, context_rows, original_items, negative_input):
        return self._choose_available_negatives(np.asarray(context_rows, dtype=np.int64), original_items)


class PopularityNegativeSampler(NegativeSampler):
    """Proportional to ``popularity ** smoothing_factor``: popular non-interacted items are harder negatives.

    :param smoothing_factor: 1.0 = pure popularity, 0.0 = uniform, 0.5 = smoothed.
    :param popularity_column: Column with an external popularity score per item
        (first value per item); interaction counts when omitted.
    """

    def __init__(self, smoothing_factor: float = 0.5, popularity_column: Optional[str] = None) -> None:
        self.smoothing_factor = smoothing_factor
        self.popularity_column = popularity_column

    def setup(self, data_frame):
        ds = self.dataset
        freq = _item_frequencies(
            data_frame, ds._project_config.item_column.name, int(ds._max_item_idx), self.popularity_column
        )
        self._item_probabilities = ds._restrict_to_pool(np.power(freq, self.smoothing_factor))

    def sample(self, context_rows, original_items, negative_input):
        num = len(original_items)
        new_items = np.random.choice(len(self._item_probabilities), size=num, p=self._item_probabilities)
        for i in range(num):
            if new_items[i] == original_items[i]:
                new_items[i] = self.dataset._resample_except(self._item_probabilities, int(original_items[i]))
        return new_items.astype(np.int64)


class HardNegativeColumnSampler(NegativeSampler):
    """Pre-computed hard negatives from a list column of the interactions.

    A ``hard_negative_ratio`` share of the slots draws from the context row's
    list (e.g. items a previous model ranked high but the user skipped); the
    rest, and rows with an empty list, draw uniformly.

    :param hard_negative_column: Column holding a list of item indices per row.
    :param hard_negative_ratio: Share of slots drawn from that column.
    """

    def __init__(self, hard_negative_column: str = "hard_negatives", hard_negative_ratio: float = 0.5) -> None:
        self.hard_negative_column = hard_negative_column
        self.hard_negative_ratio = hard_negative_ratio

    def setup(self, data_frame):
        self._hard_negative_ratio = self.hard_negative_ratio
        self._has_hard_negatives = self.hard_negative_column in data_frame.columns
        if self._has_hard_negatives:
            self._hard_negatives = data_frame[self.hard_negative_column].values
            if len(self._hard_negatives) > 0 and isinstance(self._hard_negatives[0], str):
                import ast

                self._hard_negatives = np.array([ast.literal_eval(v) for v in self._hard_negatives], dtype=object)

    def sample(self, context_rows, original_items, negative_input):
        num = len(original_items)
        new_items = np.empty(num, dtype=np.int64)
        num_hard = int(num * self._hard_negative_ratio) if self._has_hard_negatives else 0
        for i in range(num_hard):
            candidates = self._hard_negatives[context_rows[i]]
            if len(candidates) > 0:
                new_items[i] = _choose_except(list(candidates), original_items[i])
            else:
                new_items[i] = self.dataset._random_negative(original_items[i])
        new_items[num_hard:] = self.dataset._random_negatives(original_items[num_hard:])
        return new_items


ItemFirstSeen = Union[Dict[int, float], Callable[..., Dict[int, float]]]


class TimeAwareNegativeSampler(NegativeSampler):
    """Only items that already existed at the interaction's time (no temporal leakage).

    Needs ``ProjectConfig.timestamp_column_name`` in the data. Falls back to
    uniform when the column is missing.

    :param item_first_seen: ``{item_idx: first_seen_timestamp}``, or a 0-/1-arg
        callable (``(index_mapping) -> dict``) resolved at dataset construction.
        Inferred as the earliest interaction per item when omitted.
    """

    def __init__(self, item_first_seen: Optional[ItemFirstSeen] = None) -> None:
        self.item_first_seen = item_first_seen

    def setup(self, data_frame):
        ds = self.dataset
        config = ds._project_config
        ts_col = config.timestamp_column_name
        self._timestamps = data_frame[ts_col].values if ts_col in data_frame.columns else None

        item_first_seen = self.item_first_seen
        if callable(item_first_seen):
            try:
                sig = inspect.signature(item_first_seen)
                arity = len(
                    [
                        p
                        for p in sig.parameters.values()
                        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                        and p.default is inspect.Parameter.empty
                    ]
                )
            except (TypeError, ValueError):
                arity = 0
            item_first_seen = item_first_seen(ds._index_mapping) if arity >= 1 else item_first_seen()

        if item_first_seen is not None:
            self._item_first_seen = item_first_seen
        elif self._timestamps is not None:
            self._item_first_seen = data_frame.groupby(config.item_column.name)[ts_col].min().to_dict()
        else:
            self._item_first_seen = None

        if self._item_first_seen is not None:
            max_idx = int(ds._max_item_idx) + 1
            self._first_seen_array = np.full(max_idx, np.inf)
            for item_idx, ts in self._item_first_seen.items():
                if 0 <= item_idx < max_idx:
                    self._first_seen_array[item_idx] = ts
            self._items_sorted_by_time = np.argsort(self._first_seen_array)
            self._first_seen_sorted = self._first_seen_array[self._items_sorted_by_time]

    def _sample_item_before(self, timestamp: float, exclude: int) -> int:
        """Sample a random item whose first_seen <= timestamp, excluding `exclude`."""
        if self._item_first_seen is None:
            return self.dataset._random_negative(exclude)
        pos = np.searchsorted(self._first_seen_sorted, timestamp, side="right")
        if pos == 0:
            return self.dataset._random_negative(exclude)
        eligible = self._items_sorted_by_time[:pos]
        if len(eligible) <= 1:
            return eligible[0] if len(eligible) == 1 else exclude
        for _ in range(10):
            chosen = eligible[np.random.randint(0, len(eligible))]
            if chosen != exclude:
                return int(chosen)
        return int(eligible[0]) if eligible[0] != exclude else int(eligible[-1])

    def sample(self, context_rows, original_items, negative_input):
        if self._timestamps is None:
            return self.dataset._random_negatives(original_items)
        timestamps = self._timestamps[context_rows]
        return np.array(
            [self._sample_item_before(ts, item_idx) for ts, item_idx in zip(timestamps, original_items)],
            dtype=np.int64,
        )


class CurriculumNegativeSampler(NegativeSampler):
    """Uniform negatives at first, shifting toward popularity-weighted (harder) ones over the epochs.

    The training loop calls :meth:`set_epoch` at the start of every epoch.

    :param total_epochs: Epoch at which the difficulty reaches 1 (pure popularity).
    :param warmup_epochs: Initial epochs with purely uniform negatives.
    :param smoothing_factor: Popularity exponent at full difficulty.
    """

    def __init__(self, total_epochs: int = 20, warmup_epochs: int = 3, smoothing_factor: float = 0.75) -> None:
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.smoothing_factor = smoothing_factor

    def setup(self, data_frame):
        ds = self.dataset
        max_idx = int(ds._max_item_idx)
        self._total_epochs = self.total_epochs
        self._warmup_epochs = self.warmup_epochs
        self._current_epoch = 0
        self._difficulty = 0.0
        freq = _item_frequencies(data_frame, ds._project_config.item_column.name, max_idx)
        self._popularity_probs = ds._restrict_to_pool(np.power(freq, self.smoothing_factor))
        self._uniform_probs = ds._restrict_to_pool(np.ones(max_idx + 1, dtype=np.float64))
        self._update_sampling_distribution()

    def set_epoch(self, epoch: int) -> None:
        self._current_epoch = epoch
        if epoch < self._warmup_epochs:
            self._difficulty = 0.0
        else:
            progress = (epoch - self._warmup_epochs) / max(1, self._total_epochs - self._warmup_epochs)
            self._difficulty = min(1.0, progress)
        self._update_sampling_distribution()

    def _update_sampling_distribution(self) -> None:
        d = self._difficulty
        self._current_probs = (1 - d) * self._uniform_probs + d * self._popularity_probs
        self._current_probs /= self._current_probs.sum()

    def sample(self, context_rows, original_items, negative_input):
        num = len(original_items)
        new_items = np.random.choice(len(self._current_probs), size=num, p=self._current_probs)
        for i in range(num):
            if new_items[i] == original_items[i]:
                new_items[i] = self.dataset._resample_except(self._current_probs, int(original_items[i]))
        return new_items.astype(np.int64)


class EmbeddingNeighborNegativeSampler(NegativeSampler):
    """Hard negatives from a pre-computed top-K nearest-neighbour table of the positive item.

    :param neighbors_path: Pickle of ``{item_uuid: [neighbor_uuid, ...]}`` (e.g. a CF / embedding kNN job).
    :param uniform_fallback_ratio: Share of slots drawn uniformly instead (keeps easy negatives).
    :param top_k_use: Neighbours considered per item.
    """

    def __init__(
        self, neighbors_path: Optional[str] = None, uniform_fallback_ratio: float = 0.2, top_k_use: int = 50
    ) -> None:
        self.neighbors_path = neighbors_path
        self.uniform_fallback_ratio = uniform_fallback_ratio
        self.top_k_use = top_k_use

    def setup(self, data_frame):
        ds = self.dataset
        self._uniform_fallback_ratio = float(self.uniform_fallback_ratio)
        self._top_k_use = int(self.top_k_use)
        if not self.neighbors_path:
            raise ValueError(
                "InteractionsWithEmbeddingHardNegativeDataset requires `neighbors_path` (path to a top-K NN pickle)."
            )
        if not os.path.isfile(self.neighbors_path):
            raise FileNotFoundError(
                f"Neighbour matrix not found at {self.neighbors_path}. Run the pre-compute step first."
            )
        self._neighbors_by_idx, matched, total = _load_neighbors(
            self.neighbors_path,
            ds._index_mapping,
            ds._project_config.item_column.name,
            int(ds._max_item_idx),
            self._top_k_use,
        )
        logger.info(
            "EmbeddingHardNegative: matched %d/%d items in index_mapping (top_k_use=%d)",
            matched,
            total,
            self._top_k_use,
        )

    def sample(self, context_rows, original_items, negative_input):
        num = len(original_items)
        max_idx = int(self.dataset._max_item_idx)
        new_items = np.empty(num, dtype=np.int64)
        n_uniform = int(num * self._uniform_fallback_ratio)
        for i in range(num):
            src = int(original_items[i])
            neighbours = self._neighbors_by_idx[src] if 0 <= src <= max_idx else np.empty(0, dtype=np.int64)
            if (i < n_uniform) or (neighbours.size == 0):
                new_items[i] = self.dataset._random_negative(src)
            else:
                pick = int(np.random.choice(neighbours))
                if pick == src and neighbours.size > 1:
                    pick = int(np.random.choice(neighbours))
                new_items[i] = pick
        return new_items


class CandidateProviderNegativeSampler(NegativeSampler):
    """Uniform over the row's ``CandidateProvider`` pool (``ProjectConfig.candidate_provider_factory``).

    Aligns training negatives with the candidate filter used at inference.
    Falls back to uniform when a row's pool is empty.

    :param provider_extras: Extra arguments forwarded to the provider factory.
    """

    def __init__(self, provider_extras: Optional[Dict[str, Any]] = None) -> None:
        self.provider_extras = provider_extras

    def setup(self, data_frame):
        from mars_rec.filtering import resolve_candidate_provider

        ds = self.dataset
        self._df_for_rows = data_frame.reset_index(drop=True)
        self._provider = resolve_candidate_provider(ds._project_config, ds._index_mapping, self.provider_extras or {})
        if self._provider is None:
            raise ValueError(
                "InteractionsWithCandidateProviderNegativeDataset requires the "
                "project_config to declare a candidate_provider_factory (or a "
                "legacy available_items_column_name)."
            )
        item_map = ds._index_mapping.get(ds._project_config.item_column.name, {}) or {}
        self._full_catalog = real_indices(item_map)

    def sample(self, context_rows, original_items, negative_input):
        new_items = np.empty(len(original_items), dtype=np.int64)
        for i, src_pos_idx in enumerate(context_rows):
            row = self._df_for_rows.iloc[int(src_pos_idx)].to_dict()
            eligible = self._provider.get_candidates(row, self._full_catalog)
            if eligible is None or len(eligible) == 0:
                new_items[i] = self.dataset._random_negative(int(original_items[i]))
                continue
            pick = int(np.random.choice(eligible))
            if pick == int(original_items[i]) and len(eligible) > 1:
                pick = int(np.random.choice(eligible))
            new_items[i] = pick
        return new_items


class DynamicNegativeSampler(NegativeSampler):
    """Dynamic negative sampling (DNS): the highest-scoring of K uniform candidates under the live model.

    Until the model is injected (``set_model``, done by the training loop) and
    for ``warmup_steps`` batches, draws one uniform candidate per slot.
    Candidates are scored with their own metadata and candidate features.

    :param candidates_per_slot: Candidates scored per slot (K); cost grows linearly.
    :param warmup_steps: Batches drawn uniformly before scoring starts.
    """

    needs_model = True

    def __init__(self, candidates_per_slot: int = 8, warmup_steps: int = 0) -> None:
        self.candidates_per_slot = candidates_per_slot
        self.warmup_steps = warmup_steps

    def setup(self, data_frame):
        self._candidates_per_slot = max(1, int(self.candidates_per_slot))
        self._warmup_steps = int(self.warmup_steps)
        self._step_counter = 0
        self._model = None
        self._device = "cpu"

    def set_model(self, model, device: str = "cpu") -> None:
        self._model = model
        self._device = device

    def _draw_candidates(self, sample_positive_indices: List[int], original_items: np.ndarray, K: int) -> np.ndarray:
        """``[slots, K]`` uniform candidates per slot, excluding the slot's positive.

        Override to draw from another pool (see :class:`CandidateProviderDynamicNegativeSampler`).
        """
        cand_items = np.empty((len(original_items), K), dtype=np.int64)
        for i, it in enumerate(original_items):
            src = int(it)
            for k in range(K):
                cand_items[i, k] = self.dataset._random_negative(src)
        return cand_items

    def _best_candidates(self, rows: List[int], originals: np.ndarray, slot_input: List[Any]) -> np.ndarray:
        """Draw K candidates per slot, score them with the model, keep the argmax."""
        cand_items = self._draw_candidates(rows, originals, K=self._candidates_per_slot)
        scores = _score_slot_candidates(self.dataset, self._model, self._device, cand_items, slot_input)
        return cand_items[np.arange(len(originals)), scores.argmax(axis=1)]

    def _dns_active(self) -> bool:
        self._step_counter += 1
        return self._model is not None and self._step_counter > self._warmup_steps

    def sample(self, context_rows, original_items, negative_input):
        if not self._dns_active():
            return self._draw_candidates(context_rows, original_items, K=1)[:, 0]
        return self._best_candidates(context_rows, original_items, negative_input)


class CandidateProviderDynamicNegativeSampler(DynamicNegativeSampler):
    """DNS whose K candidates come from the row's ``CandidateProvider`` pool instead of the whole catalog.

    The pools are precomputed once per row (``precompute_eligibles=True``,
    default) and the provider is then dropped, so DataLoader workers get a
    small, fork-safe sampler.

    :param provider_extras: Extra arguments forwarded to the provider factory.
    :param precompute_eligibles: Cache every row's pool at construction.
    :param eligibles_cap: Max pool size kept per row (random subsample).
    """

    def __init__(
        self,
        candidates_per_slot: int = 8,
        warmup_steps: int = 0,
        provider_extras: Optional[Dict[str, Any]] = None,
        precompute_eligibles: bool = True,
        eligibles_cap: Optional[int] = None,
    ) -> None:
        super().__init__(candidates_per_slot, warmup_steps)
        self.provider_extras = provider_extras
        self.precompute_eligibles = precompute_eligibles
        self.eligibles_cap = eligibles_cap

    def setup(self, data_frame):
        from mars_rec.filtering import resolve_candidate_provider

        super().setup(data_frame)
        ds = self.dataset
        self._provider = resolve_candidate_provider(ds._project_config, ds._index_mapping, self.provider_extras or {})
        if self._provider is None:
            raise ValueError(
                "InteractionsWithDynamicNegativeMiningCandidateProviderDataset "
                "requires the project_config to declare a "
                "candidate_provider_factory."
            )
        item_map = ds._index_mapping.get(ds._project_config.item_column.name, {}) or {}
        self._full_catalog = real_indices(item_map)
        self._df_for_rows = data_frame.reset_index(drop=True)
        self._eligibles_cap = None if self.eligibles_cap is None else int(self.eligibles_cap)
        self._row_eligibles: Optional[List[np.ndarray]] = None
        if self.precompute_eligibles:
            self._row_eligibles = self._precompute_row_eligibles()
            # The provider (BM25 indexes, embedding matrices...) is large and may hold
            # threads; DataLoader workers only need the cached pools.
            self._provider = None
            self._df_for_rows = None
            self._full_catalog = None

    def _precompute_row_eligibles(self) -> List[np.ndarray]:
        """Provider pool of every row, computed once (single-threaded)."""
        import time as _time

        n = len(self._df_for_rows)
        result: List[np.ndarray] = [None] * n  # type: ignore[list-item]
        logger.info("Precomputing CandidateProvider eligibles for %d rows ...", n)
        t0 = _time.time()
        log_every = max(1, n // 20)
        for i in range(n):
            row = self._df_for_rows.iloc[i].to_dict()
            elig = np.asarray(self._provider.get_candidates(row, self._full_catalog), dtype=np.int32)
            if self._eligibles_cap is not None and elig.size > self._eligibles_cap:
                elig = np.random.choice(elig, size=self._eligibles_cap, replace=False).astype(np.int32, copy=False)
            result[i] = elig
            if (i + 1) % log_every == 0 or (i + 1) == n:
                logger.info("  %d/%d rows  elapsed=%.1fs", i + 1, n, _time.time() - t0)
        logger.info("CandidateProvider precomputation done in %.1fs (%d rows)", _time.time() - t0, n)
        return result

    def _draw_candidates(self, sample_positive_indices, original_items, K):
        """K candidates per slot from the row's pool; uniform when the pool is empty."""
        cand_items = np.empty((len(original_items), K), dtype=np.int64)
        use_cache = self._row_eligibles is not None
        for i, src_pos_idx in enumerate(sample_positive_indices):
            exclude = int(original_items[i])
            if use_cache:
                eligible = self._row_eligibles[int(src_pos_idx)]
            else:
                try:
                    row = self._df_for_rows.iloc[int(src_pos_idx)].to_dict()
                except (IndexError, KeyError):
                    row = {}
                eligible = np.asarray(self._provider.get_candidates(row, self._full_catalog), dtype=np.int64)
            if eligible.size > 0:
                eligible = eligible[eligible != exclude]
            if eligible.size == 0:
                for k in range(K):
                    cand_items[i, k] = self.dataset._random_negative(exclude)
                continue
            cand_items[i, :] = np.random.choice(eligible, size=K, replace=eligible.size < K)
        return cand_items


class MixedDynamicUniformNegativeSampler(DynamicNegativeSampler):
    """Per slot: uniform with probability ``uniform_fraction``, DNS otherwise.

    Blends DNS hardness with uniform diversity (pure DNS can concentrate the
    negatives in the model's confused region).

    :param uniform_fraction: Probability, in [0, 1], that a slot is filled uniformly.
    """

    def __init__(self, candidates_per_slot: int = 8, warmup_steps: int = 0, uniform_fraction: float = 0.3) -> None:
        super().__init__(candidates_per_slot, warmup_steps)
        if not (0.0 <= uniform_fraction <= 1.0):
            raise ValueError(f"uniform_fraction must be in [0, 1], got {uniform_fraction}")
        self.uniform_fraction = float(uniform_fraction)
        self._uniform_fraction = self.uniform_fraction

    def sample(self, context_rows, original_items, negative_input):
        if not self._dns_active() or self._uniform_fraction >= 1.0:
            return self._draw_candidates(context_rows, original_items, K=1)[:, 0]
        num = len(original_items)
        uniform_mask = np.random.random(num) < self._uniform_fraction
        new_items = np.empty(num, dtype=np.int64)
        if uniform_mask.any():
            idx = np.flatnonzero(uniform_mask)
            draws = self._draw_candidates([context_rows[i] for i in idx], original_items[idx], K=1)
            new_items[idx] = draws[:, 0]
        if (~uniform_mask).any():
            idx = np.flatnonzero(~uniform_mask)
            slot_input = [col[idx] if isinstance(col, np.ndarray) and col.ndim >= 1 else col for col in negative_input]
            new_items[idx] = self._best_candidates([context_rows[i] for i in idx], original_items[idx], slot_input)
        return new_items


class MixedHardNegativeSampler(NegativeSampler):
    """Per slot, a source drawn from {nearest neighbours, popularity, uniform} by the given ratios.

    Neighbour and popularity draws fall back to the next source when they
    are unavailable or hit the positive item.

    :param neighbors_path: Neighbour pickle (required when ``ann_ratio > 0``).
    :param ann_ratio: Weight of the nearest-neighbour source (weights are renormalised).
    :param popularity_ratio: Weight of the popularity source.
    :param uniform_ratio: Weight of the uniform source.
    :param smoothing_factor: Popularity exponent.
    :param popularity_column: External popularity column (interaction counts otherwise).
    :param top_k_use: Neighbours considered per item.
    """

    def __init__(
        self,
        neighbors_path: Optional[str] = None,
        ann_ratio: float = 0.5,
        popularity_ratio: float = 0.3,
        uniform_ratio: float = 0.2,
        smoothing_factor: float = 0.5,
        popularity_column: Optional[str] = None,
        top_k_use: int = 50,
    ) -> None:
        total = ann_ratio + popularity_ratio + uniform_ratio
        if total <= 0:
            raise ValueError("Sum of mixture ratios must be > 0.")
        self.neighbors_path = neighbors_path
        self._ann_ratio = ann_ratio / total
        self._pop_ratio = popularity_ratio / total
        self._unif_ratio = uniform_ratio / total
        self.smoothing_factor = smoothing_factor
        self.popularity_column = popularity_column
        self.top_k_use = top_k_use

    def setup(self, data_frame):
        ds = self.dataset
        max_idx = int(ds._max_item_idx)
        item_col = ds._project_config.item_column.name
        self._neighbors_by_idx: List[np.ndarray] = []
        if self._ann_ratio > 0.0:
            if not self.neighbors_path or not os.path.isfile(self.neighbors_path):
                raise FileNotFoundError(
                    f"Mixed sampler with ann_ratio>0 needs neighbors_path; got {self.neighbors_path!r}"
                )
            self._neighbors_by_idx, _, _ = _load_neighbors(
                self.neighbors_path, ds._index_mapping, item_col, max_idx, self.top_k_use
            )
        freq = _item_frequencies(data_frame, item_col, max_idx, self.popularity_column)
        self._popularity_probs = ds._restrict_to_pool(np.power(freq, self.smoothing_factor))

    def _sample_one(self, src: int, source: str) -> int:
        ds = self.dataset
        if source == "ann":
            if self._neighbors_by_idx and 0 <= src <= int(ds._max_item_idx) and self._neighbors_by_idx[src].size > 0:
                pick = int(np.random.choice(self._neighbors_by_idx[src]))
                return pick if pick != src else ds._random_negative(src)
            source = "pop"
        if source == "pop":
            pick = int(np.random.choice(len(self._popularity_probs), p=self._popularity_probs))
            return pick if pick != src else ds._random_negative(src)
        return ds._random_negative(src)

    def sample(self, context_rows, original_items, negative_input):
        sources = np.random.choice(
            ["ann", "pop", "unif"], size=len(original_items), p=[self._ann_ratio, self._pop_ratio, self._unif_ratio]
        )
        return np.array(
            [self._sample_one(int(src), source=sources[i]) for i, src in enumerate(original_items)], dtype=np.int64
        )


class MixtureNegativeSampler(NegativeSampler):
    """Combine samplers: each slot is filled by a component drawn with the given weights.

    ::

        MixtureNegativeSampler([
            (UniformNegativeSampler(), 0.3),
            (PopularityNegativeSampler(smoothing_factor=0.75), 0.5),
            (TimeAwareNegativeSampler(), 0.2),
        ])

    Components must draw random context rows (``random_context``). Slots are
    grouped by component, so its random draws differ from the legacy
    ``InteractionsWithMixedHardNegativeDataset``, which interleaves them.

    :param components: ``(sampler, weight)`` pairs; weights are renormalised.
    """

    def __init__(self, components: Sequence[Tuple[NegativeSampler, float]]) -> None:
        if not components:
            raise ValueError("MixtureNegativeSampler needs at least one (sampler, weight) component")
        weights = np.asarray([float(w) for _, w in components], dtype=np.float64)
        if (weights < 0).any() or weights.sum() <= 0:
            raise ValueError(f"Mixture weights must be >= 0 with a positive sum, got {weights.tolist()}")
        not_random = [type(s).__name__ for s, _ in components if not s.random_context]
        if not_random:
            raise ValueError(f"{not_random} pick their own context rows and cannot be mixed")
        self.components = [s for s, _ in components]
        self.weights = weights / weights.sum()
        self.needs_model = any(s.needs_model for s in self.components)
        self.wants_feedback = any(s.wants_feedback for s in self.components)

    def bind(self, dataset, data_frame):
        self.dataset = dataset
        for component in self.components:
            component.bind(dataset, data_frame)

    def set_epoch(self, epoch):
        for component in self.components:
            component.set_epoch(epoch)

    def set_model(self, model, device="cpu"):
        for component in self.components:
            component.set_model(model, device)

    def required_columns(self):
        return list(dict.fromkeys(c for component in self.components for c in component.required_columns()))

    def observe(self, item_idx, per_row_loss, is_negative):
        for component in self.components:
            if component.wants_feedback:
                component.observe(item_idx, per_row_loss, is_negative)

    def sample(self, context_rows, original_items, negative_input):
        choice = np.random.choice(len(self.components), size=len(original_items), p=self.weights)
        new_items = np.empty(len(original_items), dtype=np.int64)
        for c, component in enumerate(self.components):
            idx = np.flatnonzero(choice == c)
            if idx.size == 0:
                continue
            slot_input = [col[idx] if isinstance(col, np.ndarray) and col.ndim >= 1 else col for col in negative_input]
            new_items[idx] = component.sample([context_rows[i] for i in idx], original_items[idx], slot_input)
        return new_items


class GroupFairNegativeSampler(NegativeSampler):
    """Group-fair adaptive negative sampling (FairNeg; Chen et al., WWW 2023).

    Items belong to groups (``group_column``, one value per item). The sampler
    keeps a distribution ``p`` over the groups and adapts it from the training
    feedback: groups whose positive interactions have a higher training loss
    (the model serves them worse) are sampled **less** often as negatives, so
    the model is pushed down on them less. Every ``update_every`` steps::

        L_g  = moving average of the loss of group g's positive rows   (momentum gamma)
        v    = gamma * v + alpha * (L - mean(L))
        p    = normalise(max(p - v, min_prob))

    Each negative slot draws a corpus of ``corpus_size`` uniform candidates
    (never the slot's positive nor a reserved index) and picks one with::

        P(i) = beta * fair(i) + (1 - beta) * hard(i)
        fair(i) ∝ p_{g(i)} / (|g(i)| + 1)                      over the corpus
        hard(i) = softmax(score(context, i) / temperature)     over the corpus

    The hard part scores the corpus with the live model, like
    :class:`DynamicNegativeSampler`. Until the model is injected (or with
    ``beta=1``) only the fair part is used. Items without a group share one
    extra group. Compose it with others through :class:`MixtureNegativeSampler`.

    It needs the training feedback in the main process: train with
    ``generator_workers=0`` (data-loader workers hold copies of the sampler).

    :param group_column: Column of the interactions holding each item's group.
    :param beta: Weight of the fair distribution (1 = fair only, 0 = hard only).
    :param alpha: Step size of the group-distribution update.
    :param gamma: Momentum of the loss average and of the update.
    :param corpus_size: Candidates drawn per slot.
    :param update_every: Training steps between updates of ``p``.
    :param temperature: Softmax temperature of the hard part.
    :param min_prob: Floor of every group's probability (no group is ever excluded).
    """

    wants_feedback = True

    def __init__(
        self,
        group_column: str,
        beta: float = 0.5,
        alpha: float = 0.1,
        gamma: float = 0.9,
        corpus_size: int = 16,
        update_every: int = 1,
        temperature: float = 1.0,
        min_prob: float = 1e-3,
    ) -> None:
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        if corpus_size < 1 or update_every < 1 or temperature <= 0:
            raise ValueError("corpus_size and update_every must be >= 1 and temperature > 0")
        self.group_column = group_column
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.corpus_size = int(corpus_size)
        self.update_every = int(update_every)
        self.temperature = float(temperature)
        self.min_prob = float(min_prob)
        self.needs_model = self.beta < 1.0

    def setup(self, data_frame):
        if self.group_column not in data_frame.columns:
            raise ValueError(
                f"GroupFairNegativeSampler: group_column={self.group_column!r} is not a column of the "
                f"interactions; columns: {list(data_frame.columns)}"
            )
        item_column = self.dataset._project_config.item_column.name
        max_item = int(self.dataset._max_item_idx)
        firsts = data_frame.groupby(item_column)[self.group_column].first()
        labels = sorted({str(v) for v in firsts.dropna()})
        position = {label: g for g, label in enumerate(labels)}
        none_group = len(labels)
        self.group_labels = labels + ["<none>"]
        self.item_group = np.full(max_item + 1, none_group, dtype=np.int64)
        for item, value in firsts.items():
            if 0 <= int(item) <= max_item:
                self.item_group[int(item)] = none_group if pd.isna(value) else position[str(value)]
        n_groups = len(self.group_labels)
        pool = self.dataset._negative_item_pool
        self.group_sizes = np.bincount(self.item_group[pool], minlength=n_groups).astype(np.float64)
        self.group_probs = np.where(self.group_sizes > 0, 1.0, 0.0)
        self.group_probs /= self.group_probs.sum()
        self.group_loss = np.zeros(n_groups)
        self._loss_seen = np.zeros(n_groups, dtype=bool)
        self._velocity = np.zeros(n_groups)
        self._steps = 0
        self._model = None
        self._device = "cpu"

    def set_model(self, model, device: str = "cpu") -> None:
        self._model = model
        self._device = device

    def required_columns(self):
        return [self.group_column]

    def observe(self, item_idx, per_row_loss, is_negative):
        item_idx = np.asarray(item_idx, dtype=np.int64).reshape(-1)
        loss = np.asarray(per_row_loss, dtype=np.float64).reshape(-1)
        positive = ~np.asarray(is_negative, dtype=bool).reshape(-1)
        inside = positive & (item_idx >= 0) & (item_idx < len(self.item_group)) & np.isfinite(loss)
        groups = self.item_group[item_idx[inside]]
        n_groups = len(self.group_labels)
        counts = np.bincount(groups, minlength=n_groups)
        observed = counts > 0
        if observed.any():
            batch_loss = np.bincount(groups, weights=loss[inside], minlength=n_groups)[observed] / counts[observed]
            first = observed & ~self._loss_seen
            again = observed & self._loss_seen
            self.group_loss[first] = batch_loss[first[observed]]
            self.group_loss[again] = (
                self.gamma * self.group_loss[again] + (1 - self.gamma) * batch_loss[again[observed]]
            )
            self._loss_seen |= observed
        self._steps += 1
        if self._steps % self.update_every == 0:
            self._update_group_probs()

    def _update_group_probs(self) -> None:
        """Move probability away from the groups with the highest training loss."""
        active = self._loss_seen & (self.group_sizes > 0)
        if active.sum() < 2:
            return
        gradient = np.zeros_like(self.group_loss)
        gradient[active] = self.group_loss[active] - self.group_loss[active].mean()
        self._velocity = self.gamma * self._velocity + self.alpha * gradient
        probs = np.where(self.group_sizes > 0, np.maximum(self.group_probs - self._velocity, self.min_prob), 0.0)
        self.group_probs = probs / probs.sum()

    def item_fair_weight(self, items: np.ndarray) -> np.ndarray:
        """Fair sampling weight ``p_g / (|g| + 1)`` of each item."""
        groups = self.item_group[np.clip(items, 0, len(self.item_group) - 1)]
        return self.group_probs[groups] / (self.group_sizes[groups] + 1.0)

    def sample(self, context_rows, original_items, negative_input):
        n_slots, K = len(original_items), self.corpus_size
        ds = self.dataset
        excludes = np.repeat(np.asarray(original_items, dtype=np.int64), K)
        corpus = ds._random_negatives(excludes).reshape(n_slots, K)
        fair = self.item_fair_weight(corpus)
        fair_sum = fair.sum(axis=1, keepdims=True)
        fair = np.divide(fair, fair_sum, out=np.full_like(fair, 1.0 / K), where=fair_sum > 0)
        probs = fair
        if self._model is not None and self.beta < 1.0:
            scores = _score_slot_candidates(ds, self._model, self._device, corpus, negative_input) / self.temperature
            hard = np.exp(scores - scores.max(axis=1, keepdims=True))
            hard /= hard.sum(axis=1, keepdims=True)
            probs = self.beta * fair + (1.0 - self.beta) * hard
        cumulative = np.cumsum(probs, axis=1)
        draws = np.random.random_sample(n_slots)[:, None] * cumulative[:, -1:]
        picks = np.minimum((cumulative < draws).sum(axis=1), K - 1)
        return corpus[np.arange(n_slots), picks]


__all__ = [
    "NegativeSampler",
    "UniformNegativeSampler",
    "AvailableItemsNegativeSampler",
    "PopularityNegativeSampler",
    "HardNegativeColumnSampler",
    "TimeAwareNegativeSampler",
    "CurriculumNegativeSampler",
    "EmbeddingNeighborNegativeSampler",
    "CandidateProviderNegativeSampler",
    "DynamicNegativeSampler",
    "CandidateProviderDynamicNegativeSampler",
    "MixedDynamicUniformNegativeSampler",
    "MixedHardNegativeSampler",
    "MixtureNegativeSampler",
    "GroupFairNegativeSampler",
]
