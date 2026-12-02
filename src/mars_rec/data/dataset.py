"""PyTorch Datasets wrapping the train / val / test CSVs.

This module hosts the ``Dataset`` classes a project plugs into
``ProjectConfig.dataset_class``. They share a common backbone
(:class:`InteractionsDataset`) and differ only in *how negatives are
generated* — uniform random, restricted to a per-row slate, popularity-
weighted, hard-mined via embeddings, in-batch, time-aware, curriculum,
or via a pluggable :class:`mars_rec.filtering.CandidateProvider`.

Pre-loading helpers
-------------------

- :func:`preprocess_interactions_data_frame` — runs once on the
  DataFrame before it reaches the Dataset constructor: stringifies the
  user / item columns and parses any array columns (FLOAT_ARRAY,
  INT_ARRAY, INDEXABLE_ARRAY, SEQUENCE) from their CSV-literal form.
- :func:`preprocess_metadata_data_frame` — converts the per-item
  metadata CSV into a ``{column_name: np.ndarray}`` lookup keyed by
  item index, consumed by :class:`InteractionsDataset` to attach the
  metadata vector at sample time.

Each ``__getitem__`` returns ``(inputs, output)`` where ``inputs`` is a
tuple of numpy arrays whose order matches
:attr:`ProjectConfig.input_columns`.
"""

from typing import Tuple, List, Union, Optional, Dict, Any

import contextlib
import copy
import logging
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from mars_rec.data.candidate_features import (
    FN_PARAM,
    LOOKUP_PARAM,
    apply_candidate_features,
    convert_dtype,
    resolve_candidate_lookup,
    validate_candidate_feature_fn,
)
from mars_rec.data.negative_sampling import (  # noqa: F401  (helpers re-exported for existing imports)
    AvailableItemsNegativeSampler,
    CandidateProviderDynamicNegativeSampler,
    CandidateProviderNegativeSampler,
    CurriculumNegativeSampler,
    DynamicNegativeSampler,
    EmbeddingNeighborNegativeSampler,
    GroupFairNegativeSampler,
    HardNegativeColumnSampler,
    MixedDynamicUniformNegativeSampler,
    MixedHardNegativeSampler,
    NegativeSampler,
    PopularityNegativeSampler,
    TimeAwareNegativeSampler,
    UniformNegativeSampler,
    _MAX_REJECTION_ROUNDS,
    _choice_except,
    _choose_except,
    _choose_from_pool_except,
    _choose_from_pool_except_batch,
    _choose_row_except_batch,
    _pack_ragged,
    _rand_int_except,
)
from mars_rec.meta_config import ProjectConfig, IOType, Column
from mars_rec.utils.index_mapping import real_indices
from mars_rec.utils.utils import parallel_literal_eval, use_parallel
from multiprocessing.pool import Pool
import os

logger = logging.getLogger(__name__)


def _concat_outputs(positive_output, negative_output):
    """Concatenate positive and negative outputs, handling tuple (aux) outputs."""
    if isinstance(positive_output, tuple):
        neg_zeros = [negative_output] + [np.zeros_like(negative_output) for _ in range(len(positive_output) - 1)]
        return tuple(np.concatenate([p, n]) for p, n in zip(positive_output, neg_zeros))
    return np.concatenate([positive_output, negative_output])


#: ``negative_pairing`` values of :class:`InteractionsWithNegativeSamplingDataset`.
NEGATIVE_PAIRINGS = ("random", "paired")


def _take_rows(values, order: np.ndarray):
    """``values[order]`` for an array or a tuple of arrays (aux outputs)."""
    if isinstance(values, tuple):
        return tuple(_take_rows(v, order) for v in values)
    return np.asarray(values)[order]


def literal_eval_array_columns(data_frame: pd.DataFrame, columns: List[Column], pool: Pool = None):
    """Parse list-of-values columns from their CSV string form.

    For each ``Column`` whose ``type`` is one of
    ``FLOAT_ARRAY``, ``INT_ARRAY``, ``INDEXABLE_ARRAY`` or
    ``SEQUENCE``, evaluates the per-row Python literal so the column
    holds actual lists instead of strings. Runs in parallel when a
    multiprocessing ``Pool`` is provided.
    """
    for column in columns:
        if (
            column.type in (IOType.FLOAT_ARRAY, IOType.INT_ARRAY, IOType.INDEXABLE_ARRAY, IOType.SEQUENCE)
            and column.name in data_frame
        ):
            data_frame[column.name] = parallel_literal_eval(data_frame[column.name], pool=pool)


def preprocess_interactions_data_frame(data_frame: pd.DataFrame, project_config: ProjectConfig):
    """Normalise the interactions DataFrame before it enters a Dataset.

    Casts the user / item columns to strings (so they round-trip
    cleanly through the index mapping) and parses any array columns
    listed in the project config from their CSV-literal form. The
    ``available_items_column_name`` column gets the same treatment so
    slate negatives can be sampled directly.

    Mutates and returns ``data_frame``.
    """
    if len(data_frame) == 0:
        return data_frame

    user_col = data_frame[project_config.user_column.name]
    if user_col.dtype != object:
        data_frame[project_config.user_column.name] = user_col.astype(str)

    item_col = data_frame[project_config.item_column.name]
    if item_col.dtype != object:
        data_frame[project_config.item_column.name] = item_col.astype(str)

    all_columns = (
        [
            project_config.user_column,
            project_config.item_column,
            project_config.output_column,
        ]
        + [input_column for input_column in project_config.other_input_columns]
        + [input_column for input_column in project_config.auxiliar_output_columns]
        + [input_column for input_column in project_config.metadata_columns]
    )

    # Check if any array columns actually need parsing
    has_array_columns = any(
        col.type in (IOType.FLOAT_ARRAY, IOType.INT_ARRAY, IOType.INDEXABLE_ARRAY, IOType.SEQUENCE)
        and col.name in data_frame
        for col in all_columns
    )
    needs_available_items = (
        project_config.available_items_column_name
        and project_config.available_items_column_name in data_frame.columns
        and isinstance(data_frame.iloc[0][project_config.available_items_column_name], str)
    )

    if not (has_array_columns or needs_available_items):
        return data_frame

    # One pool shared by every column, and only for large frames: spawning
    # workers costs seconds, more than parsing a few million short lists.
    pool_context = Pool(os.cpu_count()) if use_parallel(len(data_frame)) else contextlib.nullcontext()
    with pool_context as pool:
        literal_eval_array_columns(data_frame, all_columns, pool=pool)

        if needs_available_items:
            data_frame[project_config.available_items_column_name] = parallel_literal_eval(
                data_frame[project_config.available_items_column_name], pool=pool
            )

    return data_frame


def preprocess_metadata_data_frame(
    metadata_data_frame: pd.DataFrame, project_config: ProjectConfig
) -> Dict[str, np.ndarray]:
    """Build the ``{column_name: ndarray}`` lookup for ``metadata_columns``.

    Expects the metadata frame to be already indexed (i.e.
    ``transform_with_indexing`` has rewritten the item column to int
    ids) and the item id column to be contiguous starting at index 3
    (the three reserved slots: unknown, NaN, pad). Stacks each
    metadata column into a numpy array of shape ``(n_items + 3, ...)``
    keyed by item index, with the first 3 rows left as zeros for the
    reserved slots.

    :returns: Mapping from metadata column name to the stacked array,
        looked up at sample time by :class:`InteractionsDataset`.
    """
    NON_UTIL_UID = 3

    metadata_data_frame = metadata_data_frame[
        metadata_data_frame[project_config.item_column.name] != 0
    ]  # Remove unknown

    metadata_data_frame = metadata_data_frame.set_index(project_config.item_column.name, drop=False).sort_index()

    if not (np.arange(NON_UTIL_UID, len(metadata_data_frame.index) + NON_UTIL_UID) == metadata_data_frame.index).all():
        raise ValueError("The item index is not contiguous")

    embeddings_for_metadata: Dict[str, np.ndarray] = {}
    for metadata_column in project_config.metadata_columns:
        emb = metadata_data_frame[metadata_column.name].values.tolist()
        embedding = np.array(emb, dtype=metadata_column.type.dtype)
        # Match the pad dtype to the embedding so np.concatenate doesn't
        # promote a FLOAT_ARRAY (float32) to float64 — which would later
        # crash any nn.Linear that expects its parameter dtype.
        pad = np.zeros((NON_UTIL_UID,) + embedding.shape[1:], dtype=embedding.dtype)
        embedding = np.concatenate((pad, embedding))
        embeddings_for_metadata[metadata_column.name] = embedding

    return embeddings_for_metadata


class InteractionsDataset(Dataset):
    """Vectorised PyTorch ``Dataset`` over the prepared interaction CSV.

    The backbone of every Dataset in this module. On construction it
    pre-packs each declared input column into a contiguous numpy
    array (sized and dtyped per its :class:`IOType`) so that
    ``__getitem__`` becomes O(B) fancy indexing instead of per-row
    pandas access. Returns ``(inputs, output)`` where ``inputs`` is a
    tuple of numpy arrays in :attr:`ProjectConfig.input_columns` order
    plus the per-item ``metadata_columns`` (looked up by item index)
    when an ``embeddings_for_metadata`` mapping is provided.

    Subclasses add negative-sampling logic on top of this; they should
    not need to touch the input packing.

    :param data_frame: Pre-processed interactions DataFrame (returned
        by :func:`preprocess_interactions_data_frame`).
    :param embeddings_for_metadata: ``{column_name: ndarray}`` lookup
        produced by :func:`preprocess_metadata_data_frame`, or ``None``
        when the project does not declare ``metadata_columns``.
    :param project_config: The project's :class:`ProjectConfig`.
    :param index_mapping: ``{column_name: {raw: int_index}}`` used by
        a few negative-sampler variants to draw ids from the catalog.

    The optional ``candidate_feature_lookup`` (a dict, or a 0-/1-arg
    callable returning one) and ``candidate_feature_fn`` keyword arguments
    rewrite item-dependent input columns when a row is reused as a negative
    sample, keeping the features consistent with the swapped item id. See
    :mod:`mars_rec.data.candidate_features`.
    """

    def __init__(
        self,
        data_frame: pd.DataFrame,
        embeddings_for_metadata: Optional[Dict[Any, np.ndarray]],
        project_config: ProjectConfig,
        index_mapping: Dict[str, Dict[Any, int]],
        *args,
        **kwargs,
    ) -> None:
        # Pop the per-candidate feature params *before* they can leak into a
        # subclass kwargs forward (unrecognised kwargs raise). ``None`` (the
        # default) makes the override a no-op.
        self._candidate_feature_lookup_raw = kwargs.pop(LOOKUP_PARAM, None)
        self._candidate_feature_lookup: Optional[Dict[str, Any]] = None
        self._candidate_feature_fn = validate_candidate_feature_fn(kwargs.pop(FN_PARAM, None))

        self._project_config = project_config
        self._index_mapping = index_mapping
        self._input_columns: List[Column] = project_config.input_columns
        input_column_names = [input_column.name for input_column in self._input_columns]

        # Pre-resolve column→tuple-position so the override is O(1) per call.
        self._input_col_index_by_name: Dict[str, int] = {col.name: i for i, col in enumerate(self._input_columns)}

        if project_config.item_is_input:
            self._item_input_index = self._input_columns.index(project_config.item_column)

        auxiliar_output_column_names = [
            auxiliar_output_column.name for auxiliar_output_column in project_config.auxiliar_output_columns
        ]
        self._data_frame = data_frame[
            list(
                set(
                    input_column_names + [project_config.output_column.name] + auxiliar_output_column_names
                ).intersection(data_frame.columns)
            )
        ]
        self._embeddings_for_metadata = embeddings_for_metadata

        # Pre-pack each column to its target dtype/shape ONCE up front so
        # __getitem__ becomes O(B) numpy fancy indexing instead of pandas
        # iloc + per-element ``np.array(...)`` per batch. Saved O(N) times
        # the per-batch loop overhead — measured 2-3× per-batch speedup on
        # a 37-column schema with ~83k train rows.
        self._packed_inputs: Dict[str, np.ndarray] = {}
        for col in self._input_columns:
            if col.name in self._data_frame.columns:
                self._packed_inputs[col.name] = self._convert_dtype(
                    self._data_frame[col.name].values,
                    col.type,
                )
        out_col = project_config.output_column
        self._packed_output: np.ndarray = self._convert_dtype(
            self._data_frame[out_col.name].values,
            out_col.type,
        )
        self._packed_aux_outputs: List[Tuple[Column, np.ndarray]] = [
            (
                col,
                self._convert_dtype(
                    self._data_frame[col.name].values,
                    col.type,
                ),
            )
            for col in project_config.auxiliar_output_columns
            if col.name in self._data_frame.columns
        ]

    # ---------------------------------------------------------------------
    # Per-candidate feature override (used by negative samplers)
    # ---------------------------------------------------------------------
    def _resolve_candidate_lookup(self) -> Optional[Dict[str, Any]]:
        """Materialise ``candidate_feature_lookup`` on first use; cache it.

        See :func:`mars_rec.data.candidate_features.resolve_candidate_lookup`.
        """
        if self._candidate_feature_lookup is None:
            self._candidate_feature_lookup = resolve_candidate_lookup(
                self._candidate_feature_lookup_raw, self._index_mapping
            )
        return self._candidate_feature_lookup

    def _apply_candidate_features(
        self,
        input_tuple: Tuple[np.ndarray, ...],
        neg_item_indices: np.ndarray,
    ) -> Tuple[np.ndarray, ...]:
        """Rewrite item-dependent columns of ``input_tuple`` for the negative items.

        Applies the project's ``candidate_feature_lookup`` (direct lookups) and
        ``candidate_feature_fn`` (computed features) through
        :func:`mars_rec.data.candidate_features.apply_candidate_features`, the
        same helper the evaluation and inference paths use. A no-op when
        neither is configured.
        """
        lookup = self._resolve_candidate_lookup()
        if not lookup and self._candidate_feature_fn is None:
            return input_tuple
        col_idx = self._input_col_index_by_name
        input_list = list(input_tuple)
        updates = apply_candidate_features(
            {name: input_list[i] for name, i in col_idx.items() if i < len(input_list)},
            neg_item_indices,
            self._input_columns,
            lookup,
            self._candidate_feature_fn,
            item_column_name=self._project_config.item_column.name,
        )
        for name, values in updates.items():
            input_list[col_idx[name]] = values
        return tuple(input_list)

    def __len__(self) -> int:
        return self._data_frame.shape[0]

    def _convert_dtype(self, value: np.ndarray, type: IOType) -> np.ndarray:
        return convert_dtype(value, type)

    def __getitem__(
        self, indices: Union[int, List[int], slice]
    ) -> Tuple[Tuple[np.ndarray, ...], Union[np.ndarray, Tuple[np.ndarray, ...]]]:
        if isinstance(indices, int):
            indices = [indices]
        if isinstance(indices, slice):
            # Numpy fancy index doesn't accept slice → materialise a range.
            indices = list(range(len(self))[indices])
        idx = np.asarray(indices, dtype=np.int64)

        # Vectorised fetch from the pre-packed column arrays. Order follows
        # ``_input_columns`` so the returned tuple positions match the
        # model's ``forward`` signature.
        inputs = tuple(
            self._packed_inputs[col.name][idx] for col in self._input_columns if col.name in self._packed_inputs
        )

        if self._project_config.item_is_input and self._embeddings_for_metadata is not None:
            item_indices = inputs[self._item_input_index]
            inputs += tuple(
                self._embeddings_for_metadata[column.name][item_indices]
                for column in self._project_config.metadata_columns
                if column.name not in self._data_frame.columns
            )

        output: Any = self._packed_output[idx]
        if self._packed_aux_outputs:
            output = (output,) + tuple(arr[idx] for _, arr in self._packed_aux_outputs)

        return inputs, output

    def _relookup_metadata(self, input_list: list, new_item_indices: np.ndarray) -> None:
        """Re-look-up metadata columns for swapped item indices (in-place).

        After negative sampling replaces the item index, the metadata
        slots (appended after packed-input columns) still hold the
        original positive item's values.  This method overwrites them
        with the correct values for ``new_item_indices``.
        """
        if self._embeddings_for_metadata is None:
            return
        n_packed = sum(1 for c in self._input_columns if c.name in self._packed_inputs)
        offset = 0
        for col in self._project_config.metadata_columns:
            if col.name not in self._data_frame.columns:
                input_list[n_packed + offset] = self._embeddings_for_metadata[col.name][new_item_indices]
                offset += 1

    # ------------------------------------------------------------------
    # Negative-sampling helpers shared by the subclasses
    # ------------------------------------------------------------------

    @property
    def _negative_item_pool(self) -> np.ndarray:
        """Real item indices (``<= _max_item_idx``) that may be drawn as negatives.

        Excludes the reserved index-mapping slots (unknown, NaN, pad; see
        :func:`~mars_rec.utils.index_mapping.real_indices`), so a negative is
        always a real catalog item. Falls back to the legacy
        ``[0, _max_item_idx]`` range when the item mapping has no real
        entries (e.g. a hand-built mapping). Requires ``_max_item_idx``.
        """
        pool = self.__dict__.get("_negative_item_pool_cache")
        if pool is None:
            max_idx = int(self._max_item_idx)
            item_map = self._index_mapping.get(self._project_config.item_column.name) or {}
            pool = real_indices(item_map)
            pool = pool[pool <= max_idx]
            if pool.size == 0:
                pool = np.arange(0, max_idx + 1, dtype=np.int64)
            self._negative_item_pool_cache = pool
        return pool

    def _random_negative(self, exclude: int) -> int:
        """Uniform negative from :attr:`_negative_item_pool`, avoiding ``exclude``."""
        return _choose_from_pool_except(self._negative_item_pool, int(exclude))

    def _random_negatives(self, excludes: np.ndarray) -> np.ndarray:
        """Batch :meth:`_random_negative`: one negative per entry of ``excludes``."""
        return _choose_from_pool_except_batch(self._negative_item_pool, excludes)

    def _resample_except(self, probs: np.ndarray, exclude: int) -> int:
        """Redraw from ``probs`` avoiding ``exclude``; uniform pool fallback when it holds all the mass."""
        pick = _choice_except(probs, exclude)
        return self._random_negative(exclude) if pick is None else pick

    def _restrict_to_pool(self, weights: np.ndarray) -> np.ndarray:
        """Normalise ``weights`` (indexed by item idx) into a distribution over the pool.

        Mass outside :attr:`_negative_item_pool` (e.g. reserved slots) is
        dropped; when nothing in the pool has positive weight the result is
        uniform over the pool.
        """
        in_pool = np.zeros(len(weights), dtype=bool)
        pool = self._negative_item_pool
        in_pool[pool[pool < len(weights)]] = True
        w = np.where(in_pool, np.asarray(weights, dtype=np.float64), 0.0)
        total = w.sum()
        if total <= 0:
            w = in_pool.astype(np.float64)
            total = w.sum()
        return w / total


class InteractionsWithNegativeSamplingDataset(InteractionsDataset):
    """Positives plus sampled negatives; a :class:`~mars_rec.data.negative_sampling.NegativeSampler` picks the items.

    ``__len__`` stretches the epoch so ``negative_proportion`` of it is
    negatives. Index ``i < n`` returns interaction ``i`` unchanged; every
    other index is a negative slot. For each negative the dataset takes a
    context row (chosen by the sampler, random by default), replaces its
    item with the sampler's choice, re-reads that item's metadata columns
    and candidate features, and labels it ``0``. Only the item choice
    differs between strategies, so this loop is shared by all of them.

    :param negative_proportion: Share of negatives in the epoch, in ``[0, 1)``
        (``negative_pairing="random"`` only).
    :param sampler: The strategy; uniform when omitted. Each dataset works on
        a deep copy, so train / validation / test never share sampler state.
    :param negative_pairing: ``"random"`` (default): negative slots follow the
        positives and take the sampler's context rows (random interactions by
        default), so a negative usually belongs to another user. ``"paired"``:
        every interaction is a group of ``1 + negatives_per_positive`` rows, the
        positive followed by negatives built on **the same row** (same user and
        context, item replaced by the sampler). With :attr:`group_size` passed to
        :class:`~mars_rec.torch.data.FasterBatchSampler`, batches hold whole
        groups, so pairwise losses (``bpr``, ``ranknet``, ``lambdarank``) compare
        each positive with its own negatives (per-user BPR).
    :param negatives_per_positive: Negatives per positive with ``negative_pairing="paired"``.

    Pass it through ``ProjectConfig.dataset_extra_params={"sampler": ...}``,
    or use one of the ``InteractionsWith...Dataset`` shortcuts below.
    Attributes the sampler defines are readable on the dataset too.
    """

    def __init__(
        self,
        data_frame: pd.DataFrame,
        embeddings_for_metadata: Optional[Dict[str, np.ndarray]],
        project_config: ProjectConfig,
        index_mapping: Dict[str, Dict[Any, int]],
        negative_proportion: float = 0.8,
        *args,
        sampler: Optional[NegativeSampler] = None,
        negative_pairing: str = "random",
        negatives_per_positive: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(data_frame, embeddings_for_metadata, project_config, index_mapping, *args, **kwargs)
        if negative_pairing not in NEGATIVE_PAIRINGS:
            raise ValueError(f"negative_pairing must be one of {NEGATIVE_PAIRINGS}, got {negative_pairing!r}")
        if int(negatives_per_positive) < 1:
            raise ValueError(f"negatives_per_positive must be >= 1, got {negatives_per_positive}")
        self._negative_pairing = negative_pairing
        self._negatives_per_positive = int(negatives_per_positive)
        self._negative_proportion = negative_proportion
        self._max_item_idx = int(data_frame[project_config.item_column.name].max())
        self._sampler: NegativeSampler = copy.deepcopy(sampler) if sampler is not None else UniformNegativeSampler()
        self._sampler.bind(self, data_frame)

    def __getattr__(self, name: str) -> Any:
        # Only reached for attributes the dataset does not have: read them from the
        # sampler, so ``ds._hard_negatives`` / ``ds._sample_item_before`` keep working.
        sampler = self.__dict__.get("_sampler")
        if sampler is not None:
            try:
                return getattr(sampler, name)
            except AttributeError:
                pass
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def sampler(self) -> NegativeSampler:
        return self._sampler

    @property
    def needs_model(self) -> bool:
        """Whether the training loop must inject the live model (see :meth:`set_model`)."""
        return self._sampler.needs_model

    def set_model(self, model, device: str = "cpu") -> None:
        """Give a model-scoring sampler (DNS) the live model."""
        self._sampler.set_model(model, device)

    def set_epoch(self, epoch: int) -> None:
        """Called by the training loop at the start of every epoch (curriculum)."""
        self._sampler.set_epoch(epoch)

    @property
    def wants_feedback(self) -> bool:
        """Whether the sampler adapts to the training loss (see :meth:`observe`)."""
        return bool(getattr(self._sampler, "wants_feedback", False))

    def observe(self, item_idx: np.ndarray, per_row_loss: np.ndarray, is_negative: np.ndarray) -> None:
        """Forward a training step's per-row losses to the sampler (FairNeg)."""
        self._sampler.observe(item_idx, per_row_loss, is_negative)

    @property
    def group_size(self) -> int:
        """Rows per (positive, negatives) group: ``1 + negatives_per_positive`` when paired, else 1."""
        return 1 + self._negatives_per_positive if self._negative_pairing == "paired" else 1

    def __len__(self) -> int:
        n = super().__len__()
        if self._negative_pairing == "paired":
            return n * self.group_size
        return n + int((1 / (1 - self._negative_proportion) - 1) * n)

    def _negatives(self, context_rows: List[int]) -> Tuple[List[np.ndarray], np.ndarray]:
        """Negative rows built on ``context_rows``: the sampler's items, re-read metadata and candidate features."""
        negative_input, _ = super().__getitem__(context_rows)
        negative_output = self._convert_dtype(np.zeros(len(context_rows)), self._project_config.output_column.type)
        negative_input = list(negative_input)
        new_items = self._sampler.sample(context_rows, negative_input[self._item_input_index], negative_input)
        negative_input[self._item_input_index] = new_items
        self._relookup_metadata(negative_input, new_items)
        return self._apply_candidate_features(negative_input, new_items), negative_output

    def _paired_getitem(self, indices: List[int]) -> Tuple[Tuple[np.ndarray, ...], np.ndarray]:
        """Rows of the paired layout, in the order of ``indices`` (index ``g * group_size + o``)."""
        size = self.group_size
        idx = np.asarray(indices, dtype=np.int64)
        groups, offsets = idx // size, idx % size
        is_positive = offsets == 0
        positive_rows = groups[is_positive].tolist()
        negative_rows = groups[~is_positive].tolist()
        parts = []
        if positive_rows:
            parts.append(super().__getitem__(positive_rows))
        if negative_rows:
            parts.append(self._negatives(negative_rows))
        if len(parts) == 1:
            inputs, output = parts[0]
            inputs = tuple(inputs)
        else:
            inputs = tuple(np.concatenate([p, n_]) for p, n_ in zip(parts[0][0], parts[1][0]))
            output = _concat_outputs(parts[0][1], parts[1][1])
        # Back to the requested order: positives were stacked first, then negatives.
        stacked = np.concatenate([np.flatnonzero(is_positive), np.flatnonzero(~is_positive)])
        order = np.argsort(stacked, kind="stable")
        if np.array_equal(order, np.arange(len(order))):
            return inputs, output
        return tuple(_take_rows(x, order) for x in inputs), _take_rows(output, order)

    def __getitem__(self, indices: Union[int, List[int], slice]) -> Tuple[Tuple[np.ndarray, ...], np.ndarray]:
        if isinstance(indices, int):
            indices = [indices]
        if isinstance(indices, slice):
            indices = list(range(len(self))[indices])
        if self._negative_pairing == "paired":
            return self._paired_getitem(indices)

        n = super().__len__()
        positive_indices = [index for index in indices if index < n]
        negative_slots = [index for index in indices if index >= n]
        positive_input, positive_output = super().__getitem__(positive_indices)
        if not negative_slots:
            return positive_input, positive_output

        context_rows = self._sampler.context_rows(negative_slots, n)
        negative_input, negative_output = self._negatives(context_rows)

        if not positive_indices:
            return tuple(negative_input), negative_output
        return (
            tuple(np.concatenate([p, n_]) for p, n_ in zip(positive_input, negative_input)),
            _concat_outputs(positive_output, negative_output),
        )


# =============================================================================
# Shortcuts: one class per sampler, with the historical constructor arguments
# =============================================================================


class InteractionsWithNegativeItemGenerationDataset(InteractionsWithNegativeSamplingDataset):
    """Uniform negatives over the catalog (:class:`~mars_rec.data.negative_sampling.UniformNegativeSampler`).

    The default choice for "BCE + implicit feedback" projects (``examples/movielens``, ``examples/lastfm``).
    """

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=UniformNegativeSampler(),
            **kwargs,
        )


class InteractionsWithNegativeItemGenerationByAvailableItemsDataset(InteractionsWithNegativeSamplingDataset):
    """Negatives from each row's slate (:class:`~mars_rec.data.negative_sampling.AvailableItemsNegativeSampler`).

    See ``examples/movielens100k_slate``.
    """

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=AvailableItemsNegativeSampler(),
            **kwargs,
        )


class InteractionsWithPopularityBasedNegativeSamplingDataset(InteractionsWithNegativeSamplingDataset):
    """Popularity-weighted negatives (:class:`~mars_rec.data.negative_sampling.PopularityNegativeSampler`)."""

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        smoothing_factor=0.5,
        popularity_column=None,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=PopularityNegativeSampler(smoothing_factor, popularity_column),
            **kwargs,
        )


class InteractionsWithHardNegativeMiningDataset(InteractionsWithNegativeSamplingDataset):
    """Pre-computed hard negatives from a column (:class:`~mars_rec.data.negative_sampling.HardNegativeColumnSampler`)."""

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        hard_negative_column="hard_negatives",
        hard_negative_ratio=0.5,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=HardNegativeColumnSampler(hard_negative_column, hard_negative_ratio),
            **kwargs,
        )


class InteractionsWithInBatchNegativesDataset(InteractionsWithNegativeSamplingDataset):
    """Exposes the batch's positive items as an auxiliary output for in-batch-negative losses.

    Returns ``(inputs, (output, in_batch_items))``: ``in_batch_items`` are the
    positive item indices of the batch, from which the loss builds negative
    pairs. With ``include_random_negatives=True`` the epoch also gets
    ``random_negative_proportion`` uniform negatives.
    """

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        include_random_negatives=False,
        random_negative_proportion=0.2,
        *args,
        **kwargs,
    ):
        self._include_random_negatives = include_random_negatives
        self._random_negative_proportion = random_negative_proportion
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            random_negative_proportion if include_random_negatives else 0.0,
            *args,
            sampler=UniformNegativeSampler(),
            **kwargs,
        )

    def __getitem__(
        self, indices: Union[int, List[int], slice]
    ) -> Tuple[Tuple[np.ndarray, ...], Union[np.ndarray, Tuple[np.ndarray, ...]]]:
        if isinstance(indices, int):
            indices = [indices]
        if isinstance(indices, slice):
            indices = list(range(len(self))[indices])
        input_, output = super().__getitem__(indices)
        n_positive = sum(1 for index in indices if index < InteractionsDataset.__len__(self))
        if self._project_config.item_is_input:
            in_batch_items = input_[self._item_input_index][:n_positive].copy()
        else:
            in_batch_items = np.array([], dtype=np.int64)
        return input_, (output, in_batch_items)


class InteractionsWithTimeAwareNegativeSamplingDataset(InteractionsWithNegativeSamplingDataset):
    """Negatives that existed at interaction time (:class:`~mars_rec.data.negative_sampling.TimeAwareNegativeSampler`)."""

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        item_first_seen=None,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=TimeAwareNegativeSampler(item_first_seen),
            **kwargs,
        )


class InteractionsWithCurriculumNegativeSamplingDataset(InteractionsWithNegativeSamplingDataset):
    """Uniform → popularity-weighted over the epochs (:class:`~mars_rec.data.negative_sampling.CurriculumNegativeSampler`)."""

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        total_epochs=20,
        warmup_epochs=3,
        smoothing_factor=0.75,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=CurriculumNegativeSampler(total_epochs, warmup_epochs, smoothing_factor),
            **kwargs,
        )


class InteractionsWithEmbeddingHardNegativeDataset(InteractionsWithNegativeSamplingDataset):
    """Nearest-neighbour hard negatives (:class:`~mars_rec.data.negative_sampling.EmbeddingNeighborNegativeSampler`)."""

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        neighbors_path=None,
        uniform_fallback_ratio=0.2,
        top_k_use=50,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=EmbeddingNeighborNegativeSampler(neighbors_path, uniform_fallback_ratio, top_k_use),
            **kwargs,
        )


class InteractionsWithCandidateProviderNegativeDataset(InteractionsWithNegativeSamplingDataset):
    """Negatives from the row's CandidateProvider pool (:class:`~mars_rec.data.negative_sampling.CandidateProviderNegativeSampler`)."""

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        provider_extras=None,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=CandidateProviderNegativeSampler(provider_extras),
            **kwargs,
        )


class InteractionsWithDynamicNegativeMiningDataset(InteractionsWithNegativeSamplingDataset):
    """Model-scored hard negatives, DNS (:class:`~mars_rec.data.negative_sampling.DynamicNegativeSampler`)."""

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        candidates_per_slot=8,
        warmup_steps=0,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=DynamicNegativeSampler(candidates_per_slot, warmup_steps),
            **kwargs,
        )


class InteractionsWithDynamicNegativeMiningCandidateProviderDataset(InteractionsWithNegativeSamplingDataset):
    """DNS over the row's CandidateProvider pool (:class:`~mars_rec.data.negative_sampling.CandidateProviderDynamicNegativeSampler`)."""

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        candidates_per_slot=8,
        warmup_steps=0,
        provider_extras=None,
        precompute_eligibles=True,
        eligibles_cap=None,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=CandidateProviderDynamicNegativeSampler(
                candidates_per_slot, warmup_steps, provider_extras, precompute_eligibles, eligibles_cap
            ),
            **kwargs,
        )


class InteractionsWithMixedDnsUniformDataset(InteractionsWithNegativeSamplingDataset):
    """Per-slot mix of uniform and DNS (:class:`~mars_rec.data.negative_sampling.MixedDynamicUniformNegativeSampler`)."""

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        candidates_per_slot=8,
        warmup_steps=0,
        uniform_fraction=0.3,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=MixedDynamicUniformNegativeSampler(candidates_per_slot, warmup_steps, uniform_fraction),
            **kwargs,
        )


class InteractionsWithMixedHardNegativeDataset(InteractionsWithNegativeSamplingDataset):
    """Neighbours / popularity / uniform mixture (:class:`~mars_rec.data.negative_sampling.MixedHardNegativeSampler`)."""

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        neighbors_path=None,
        ann_ratio=0.5,
        popularity_ratio=0.3,
        uniform_ratio=0.2,
        smoothing_factor=0.5,
        popularity_column=None,
        top_k_use=50,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=MixedHardNegativeSampler(
                neighbors_path,
                ann_ratio,
                popularity_ratio,
                uniform_ratio,
                smoothing_factor,
                popularity_column,
                top_k_use,
            ),
            **kwargs,
        )


class InteractionsWithGroupFairNegativeSamplingDataset(InteractionsWithNegativeSamplingDataset):
    """Group-fair adaptive negatives, FairNeg (:class:`~mars_rec.data.negative_sampling.GroupFairNegativeSampler`).

    Train with ``generator_workers=0``: the sampler adapts to the training loss
    in the main process.
    """

    def __init__(
        self,
        data_frame,
        embeddings_for_metadata,
        project_config,
        index_mapping,
        negative_proportion=0.8,
        group_column="item_group",
        beta=0.5,
        alpha=0.1,
        gamma=0.9,
        corpus_size=16,
        update_every=1,
        temperature=1.0,
        *args,
        **kwargs,
    ):
        super().__init__(
            data_frame,
            embeddings_for_metadata,
            project_config,
            index_mapping,
            negative_proportion,
            *args,
            sampler=GroupFairNegativeSampler(
                group_column,
                beta=beta,
                alpha=alpha,
                gamma=gamma,
                corpus_size=corpus_size,
                update_every=update_every,
                temperature=temperature,
            ),
            **kwargs,
        )
