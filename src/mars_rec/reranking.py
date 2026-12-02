"""Re-ranking: reorder the model's top candidates after scoring (diversity, calibration, exposure fairness).

A :class:`Reranker` receives, for every query, the model's top ``rerank_depth``
candidates in model order (:class:`RerankQuery`) and returns the positions of
the ``n`` it serves, best first. Three kinds are supported, chosen with two
class attributes:

- **stateless** (default): each query on its own, e.g. :class:`MMRReranker`.
- **stateful** (``stateful = True``): queries are replayed in stream order
  (by timestamp when the data has one) and :meth:`Reranker.observe` is called
  with every served list, so the state (e.g. the exposure already given to
  each item group) shapes the next list, e.g. :class:`ExposureControllerReranker`.
- **batch** (``batch = True``): :meth:`Reranker.rerank_batch` re-ranks blocks
  of ``block_size`` queries jointly (allocation over a set of requests); the
  last block holds the remainder.

:meth:`Reranker.reset` is called with a :class:`RerankContext` before every
evaluation, so state never leaks from one evaluation into the next. The context
carries a ``numpy.random.Generator`` seeded from the run's seed: rerankers that
draw random numbers use it and stay reproducible.

Where it runs:

- ``mars-rec evaluate --task-id … --reranker module.Class --reranker-params '{…}'``
  (:func:`mars_rec.simulation.training.run_evaluate`) evaluates the re-ranked
  lists with the full protocol (:func:`mars_rec.evaluation.evaluate_rankings`)
  into ``eval/<name>/``; the training-time metrics are left alone.
- ``mars-rec predict … --reranker …`` (:func:`mars_rec.inference.run_inference`)
  re-ranks the served top-k.

What a reranker can see beyond the candidates is opt-in, with class attributes:

- ``needs_model = True``: :attr:`RerankContext.model`, the trained module (``eval()``,
  on the evaluation device), e.g. to call a learned correction head per step.
- ``needs_inputs = True``: :attr:`RerankQuery.inputs`, the query's model inputs as the
  evaluation scored them (one row per tensor, in ``forward()`` order).
- ``needs_validation_reference = True``: :attr:`RerankContext.reference_group_shares`,
  each item group's exposure share in the **plain** ranking of the **validation** split
  (whatever split is re-ranked, so test numbers never leak), for calibrated baselines.

:attr:`RerankContext.task_dir` is always the evaluated run's directory (``None`` outside
a run), and the string ``"${task_dir}"`` in reranker parameters (``--reranker-params``,
``--reranker-grid``) is replaced by it (:func:`resolve_task_dir`), so one grid file
serves every run.

Rerankers are referenced by dotted path, like models; the built-in ones are
deliberately small and domain-agnostic (the item columns they use are
parameters). Others belong in your project.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RerankContext:
    """What a reranker may read besides the query: item attributes and a seeded generator.

    :ivar n_items: Size of the item index space (attribute arrays have this length).
    :ivar item_attributes: ``{column: values}`` with ``values[item_idx]`` the item's value of
        that column (``None`` when unknown), for the columns of :meth:`Reranker.required_item_columns`.
    :ivar rng: Generator seeded from the run seed.
    :ivar catalog: Item indices of the catalogue.
    :ivar exposure_k: Cut-off of the exposure metric the evaluation reports and an exposure
        controller should drive (``exposure_tv@k``): the smallest evaluated ``k`` >= 10.
    :ivar position_weight: The evaluation's exposure position weight (``ranking_group_position_weight``):
        ``"uniform"`` or ``"dcg"``.
    :ivar task_dir: Directory of the evaluated run (read its ``metadata.json`` / ``params.json``
        through :mod:`mars_rec.utils.files`); ``None`` outside a run.
    :ivar model: The trained module in ``eval()`` mode, on the evaluation device; only for a
        reranker with ``needs_model = True``.
    :ivar reference_group_shares: ``{group label: share}``, the plain ranking's exposure share
        of each item group on the **validation** split (``group_share_<g>@exposure_k``); only for
        a reranker with ``needs_validation_reference = True``.
    :ivar query_inputs: ``index -> inputs`` of the evaluated queries (what fills
        :attr:`RerankQuery.inputs` for ``needs_inputs = True``).
    """

    n_items: int
    item_attributes: Dict[str, np.ndarray] = field(default_factory=dict)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    catalog: Optional[np.ndarray] = None
    exposure_k: int = 10
    position_weight: str = "uniform"
    task_dir: Optional[str] = None
    model: Optional[Any] = field(default=None, repr=False)
    reference_group_shares: Optional[Dict[str, float]] = None
    query_inputs: Optional[Callable[[int], Tuple[Any, ...]]] = field(default=None, repr=False)

    def attribute(self, column: str) -> np.ndarray:
        if column not in self.item_attributes:
            raise KeyError(
                f"item attribute {column!r} is not in the rerank context ({sorted(self.item_attributes)}); "
                "list it in the reranker's required_item_columns()"
            )
        return self.item_attributes[column]


@dataclass
class RerankQuery:
    """One query to re-rank.

    :ivar candidates: The model's top candidates (item indices), best first.
    :ivar scores: Their model scores.
    :ivar user: The query's user (index).
    :ivar timestamp: The query's timestamp, when the data has one.
    :ivar index: Position of the query in the evaluated set.
    :ivar inputs: The query's model inputs (tensors with one row, in ``forward()`` order: what
        ``encode_query`` / ``forward`` received when the query was scored); only for a reranker
        with ``needs_inputs = True``.
    """

    candidates: np.ndarray
    scores: np.ndarray
    user: Any = None
    timestamp: Optional[float] = None
    index: int = 0
    inputs: Optional[Tuple[Any, ...]] = field(default=None, repr=False)


class Reranker:
    """Base class: re-orders a query's candidates. Subclasses implement :meth:`rerank`.

    Constructor keyword arguments are the reranker's parameters
    (``--reranker-params``); keep them JSON-serialisable.
    """

    stateful: bool = False
    batch: bool = False
    #: Receive the trained module as :attr:`RerankContext.model`.
    needs_model: bool = False
    #: Receive each query's model inputs as :attr:`RerankQuery.inputs`.
    needs_inputs: bool = False
    #: Receive the plain validation ranking's group shares as :attr:`RerankContext.reference_group_shares`.
    needs_validation_reference: bool = False

    def required_item_columns(self) -> List[str]:
        """Columns whose per-item values the reranker reads from :attr:`RerankContext.item_attributes`."""
        return []

    def reset(self, context: RerankContext) -> None:
        """Start an evaluation: forget any state. Subclasses call ``super().reset(context)``."""
        self.context = context

    def rerank(self, query: RerankQuery, n: int) -> np.ndarray:
        """Positions into ``query.candidates`` of the ``n`` items to serve, best first."""
        raise NotImplementedError

    def rerank_batch(self, queries: Sequence[RerankQuery], n: int) -> List[np.ndarray]:
        """Re-rank a block of queries jointly (``batch = True``). Defaults to :meth:`rerank` per query."""
        return [self.rerank(query, n) for query in queries]

    def observe(self, served_items: np.ndarray) -> None:
        """Feedback for stateful rerankers: the items served for the last query, best first."""

    def describe(self) -> Dict[str, Any]:
        """Name and parameters, recorded in the evaluation protocol."""
        params = {k: v for k, v in vars(self).items() if not k.startswith("_") and k != "context"}
        return {"class": f"{type(self).__module__}.{type(self).__name__}", "params": params}


class IdentityReranker(Reranker):
    """Keeps the model's order. Evaluating with it reproduces the plain metrics exactly."""

    def rerank(self, query: RerankQuery, n: int) -> np.ndarray:
        return np.arange(min(n, len(query.candidates)))


def _relevance(scores: np.ndarray) -> np.ndarray:
    """Scores min-max normalised to ``[0, 1]`` within the query (constant scores → 1)."""
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=-np.inf)
    finite = np.isfinite(scores)
    if not finite.any():
        return np.zeros(len(scores))
    lo, hi = scores[finite].min(), scores[finite].max()
    out = np.where(finite, scores, lo)
    return (out - lo) / (hi - lo) if hi > lo else np.ones(len(scores))


def _is_vector(value: Any) -> bool:
    return isinstance(value, (list, tuple, np.ndarray))


class MMRReranker(Reranker):
    """Maximal marginal relevance (Carbonell & Goldstein, 1998): trade relevance for diversity.

    Greedily picks ``argmax λ · rel(i) − (1 − λ) · max_{j selected} sim(i, j)``,
    with ``rel`` the model scores min-max normalised within the query. The
    similarity comes from an item column: cosine similarity when its values are
    vectors (embeddings), else 1 for items with the same value (genre, provider)
    and 0 otherwise; items without a value are similar to nothing.

    :param similarity_column: Item column defining the similarity.
    :param lambda_: Weight of relevance (1 = the model's order).
    """

    def __init__(self, similarity_column: str, lambda_: float = 0.7) -> None:
        if not 0.0 <= lambda_ <= 1.0:
            raise ValueError(f"lambda_ must be in [0, 1], got {lambda_}")
        self.similarity_column = similarity_column
        self.lambda_ = float(lambda_)

    def required_item_columns(self) -> List[str]:
        return [self.similarity_column]

    def _similarity(self, items: np.ndarray) -> np.ndarray:
        values = self.context.attribute(self.similarity_column)[items]
        known = np.array([v is not None and not (isinstance(v, float) and np.isnan(v)) for v in values])
        if known.any() and _is_vector(values[known][0]):
            dim = len(values[known][0])
            vectors = np.stack([np.asarray(v, dtype=np.float64) if k else np.zeros(dim) for v, k in zip(values, known)])
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
            return vectors @ vectors.T
        keys = np.array([str(v) if k else f"\0{i}" for i, (v, k) in enumerate(zip(values, known))])
        return (keys[:, None] == keys[None, :]).astype(np.float64)

    def rerank(self, query: RerankQuery, n: int) -> np.ndarray:
        n = min(n, len(query.candidates))
        if n == 0 or self.lambda_ == 1.0:
            return np.arange(n)
        rel = _relevance(query.scores)
        sim = self._similarity(np.asarray(query.candidates, dtype=np.int64))
        chosen: List[int] = []
        max_sim = np.zeros(len(rel))
        available = np.ones(len(rel), dtype=bool)
        for _ in range(n):
            mmr = np.where(available, self.lambda_ * rel - (1.0 - self.lambda_) * max_sim, -np.inf)
            pick = int(np.argmax(mmr))  # ties: the earlier (higher-ranked) candidate
            chosen.append(pick)
            available[pick] = False
            max_sim = np.maximum(max_sim, sim[pick])
        return np.asarray(chosen, dtype=np.int64)


class ExposureControllerReranker(Reranker):
    """Proportional exposure controller over a stream of queries (FairCo-style; Morik et al., SIGIR 2020).

    Items belong to groups: the value(s) of ``group_column`` per item, parsed like the
    evaluation's ``ranking_item_group_column``
    (:meth:`mars_rec.evaluation.ItemGroups.from_values`), so labels, multi-label
    membership and the ``catalog`` target are the evaluation's. Items without a value
    are left alone. The reranker keeps the exposure already served to each group
    (``1 / log2(rank + 1)`` per served position; a multi-label item counts for each of
    its groups, as in the exposure metrics) and, for the next query, ranks by::

        rel(i) + strength · agg_{g ∈ groups(i)} (w_g − x_g)

    with ``rel`` the scores min-max normalised within the query, ``x`` the groups'
    share of the exposure served so far, ``w`` the target share and ``agg`` the mean
    (or max) over the item's groups. Groups below their target move up until the
    served exposure follows ``w``. Stateful: the evaluation replays queries in stream
    order and calls :meth:`observe`.

    **What the state measures.** By default the served exposure counts every served
    item (``max(ks)`` per list in the evaluation) with DCG weights, which is not the
    quantity ``exposure_tv@k`` reports (the top-``k`` items, uniform weights unless
    ``ranking_group_position_weight=dcg``). Set ``exposure_k="eval"`` and
    ``position_weight="eval"`` to count exactly what the evaluation measures (from the
    :class:`RerankContext`), or give them explicitly. With ``mode="relative"`` the boost
    is the relative error ``(w_g − x_g) / max(w_g, relative_eps)``, which pushes groups
    with small targets without a huge ``strength``.

    :param group_column: Item column holding each item's group (or list of groups).
    :param target: ``"uniform"``, ``"catalog"`` (each group's share of the catalogue
        memberships) or weights ``{group: weight}``.
    :param strength: Gain of the controller (0 = the model's order).
    :param group_aggregate: How a multi-label item's boost combines its groups' errors:
        ``"mean"`` (default) or ``"max"``. Single-label items are unaffected.
    :param exposure_k: Served items counted per list: ``None`` (default, every served
        item), an integer, or ``"eval"`` (the evaluation's ``exposure_k``).
    :param position_weight: Weight of a served rank: ``None`` (default, ``"dcg"``),
        ``"uniform"``, ``"dcg"`` or ``"eval"`` (the evaluation's position weight).
    :param mode: ``"absolute"`` (default, ``w_g − x_g``) or ``"relative"``
        (``(w_g − x_g) / max(w_g, relative_eps)``).
    :param relative_eps: Floor of ``w_g`` in the relative error.
    """

    stateful = True

    def __init__(
        self,
        group_column: str,
        target: Any = "uniform",
        strength: float = 1.0,
        group_aggregate: str = "mean",
        exposure_k: Any = None,
        position_weight: Optional[str] = None,
        mode: str = "absolute",
        relative_eps: float = 1e-3,
    ) -> None:
        if strength < 0:
            raise ValueError(f"strength must be >= 0, got {strength}")
        if group_aggregate not in ("mean", "max"):
            raise ValueError(f"group_aggregate must be 'mean' or 'max', got {group_aggregate!r}")
        if not (exposure_k is None or exposure_k == "eval" or (isinstance(exposure_k, int) and exposure_k > 0)):
            raise ValueError(f"exposure_k must be None, a positive integer or 'eval', got {exposure_k!r}")
        if position_weight not in (None, "uniform", "dcg", "eval"):
            raise ValueError(f"position_weight must be None, 'uniform', 'dcg' or 'eval', got {position_weight!r}")
        if mode not in ("absolute", "relative"):
            raise ValueError(f"mode must be 'absolute' or 'relative', got {mode!r}")
        if relative_eps <= 0:
            raise ValueError(f"relative_eps must be > 0, got {relative_eps}")
        self.group_column = group_column
        self.target = target
        self.strength = float(strength)
        self.group_aggregate = group_aggregate
        self.exposure_k = exposure_k
        self.position_weight = position_weight
        self.mode = mode
        self.relative_eps = float(relative_eps)

    def required_item_columns(self) -> List[str]:
        return [self.group_column]

    def reset(self, context: RerankContext) -> None:
        from mars_rec.evaluation import ItemGroups

        super().reset(context)
        if not (isinstance(self.target, Mapping) or self.target in ("uniform", "catalog")):
            raise ValueError(f"target must be 'uniform', 'catalog' or {{group: weight}}, got {self.target!r}")
        catalog = context.catalog if context.catalog is not None else np.arange(context.n_items)
        try:
            groups = ItemGroups.from_values(context.attribute(self.group_column), target=self.target, catalog=catalog)
        except ValueError as e:
            raise ValueError(f"ExposureControllerReranker ({self.group_column!r}): {e}") from e
        self._labels = groups.labels
        self._membership = groups.membership
        self._n_groups = self._membership.sum(axis=1)
        self._target = groups.target
        self._exposure = np.zeros(len(self._labels))
        self._k = context.exposure_k if self.exposure_k == "eval" else self.exposure_k
        weight = context.position_weight if self.position_weight == "eval" else self.position_weight
        self._weight = weight or "dcg"

    @property
    def exposure_share(self) -> np.ndarray:
        """Share of the exposure served so far per group (the target before anything is served)."""
        total = self._exposure.sum()
        return self._exposure / total if total > 0 else self._target.copy()

    def _boost(self, items: np.ndarray) -> np.ndarray:
        member = self._membership[items]
        error = self._target - self.exposure_share
        if self.mode == "relative":
            error = error / np.maximum(self._target, self.relative_eps)
        if self.group_aggregate == "max":
            boost = np.where(member > 0, error[None, :], -np.inf).max(axis=1)
            return np.where(np.isfinite(boost), boost, 0.0)
        return member @ error / np.maximum(self._n_groups[items], 1.0)

    def rerank(self, query: RerankQuery, n: int) -> np.ndarray:
        n = min(n, len(query.candidates))
        adjusted = _relevance(query.scores) + self.strength * self._boost(np.asarray(query.candidates, dtype=np.int64))
        return np.argsort(-adjusted, kind="stable")[:n]

    def observe(self, served_items: np.ndarray) -> None:
        served = np.asarray(served_items, dtype=np.int64)
        if self._k is not None:
            served = served[: self._k]
        member = self._membership[served]
        if self._weight == "uniform":
            weights = np.ones(len(member))
        else:
            weights = 1.0 / np.log2(np.arange(len(member)) + 2.0)
        self._exposure += weights @ member


TASK_DIR_PLACEHOLDER = "${task_dir}"


def resolve_task_dir(params: Any, task_dir: Optional[str]) -> Any:
    """``params`` with ``"${task_dir}"`` in string values replaced by ``task_dir`` (recursively).

    :raises ValueError: when a value uses the placeholder and there is no run directory.
    """
    if isinstance(params, Mapping):
        return {k: resolve_task_dir(v, task_dir) for k, v in params.items()}
    if isinstance(params, (list, tuple)):
        return type(params)(resolve_task_dir(v, task_dir) for v in params)
    if isinstance(params, str) and TASK_DIR_PLACEHOLDER in params:
        if not task_dir:
            raise ValueError(f"reranker parameter {params!r} uses {TASK_DIR_PLACEHOLDER} outside a run")
        return params.replace(TASK_DIR_PLACEHOLDER, str(task_dir))
    return params


def load_reranker(path_or_instance: Any, params: Optional[Mapping[str, Any]] = None) -> Reranker:
    """A :class:`Reranker` from an instance or a dotted class path plus keyword parameters."""
    if isinstance(path_or_instance, Reranker):
        if params:
            raise ValueError("reranker params are only used with a class path")
        return path_or_instance
    import importlib

    module_path, _, name = str(path_or_instance).rpartition(".")
    try:
        cls = getattr(importlib.import_module(module_path), name) if module_path else None
    except (ImportError, AttributeError) as e:
        raise ImportError(f"cannot import reranker {path_or_instance!r}: {e}") from e
    if not (isinstance(cls, type) and issubclass(cls, Reranker)):
        raise TypeError(f"{path_or_instance!r} is not a mars_rec.reranking.Reranker subclass")
    try:
        return cls(**dict(params or {}))
    except TypeError as e:
        raise TypeError(f"{cls.__name__}: invalid reranker params {dict(params or {})}: {e}") from e


def stream_order(n_queries: int, timestamps: Optional[Sequence[float]] = None) -> np.ndarray:
    """Replay order: by timestamp (stable; missing timestamps last), else the queries' order."""
    if timestamps is None:
        return np.arange(n_queries)
    ts = np.asarray(timestamps, dtype=np.float64)
    return np.lexsort((np.arange(n_queries), np.where(np.isnan(ts), np.inf, ts)))


def rerank_queries(
    reranker: Reranker,
    queries: Sequence[RerankQuery],
    n: int,
    context: RerankContext,
    block_size: int = 64,
) -> List[np.ndarray]:
    """Re-rank every query; returns the served positions per query, aligned with ``queries``.

    Calls :meth:`Reranker.reset` first. Stateful and batch rerankers see the
    queries in stream order (by ``timestamp`` when every query has one, else
    in the given order); stateful ones get :meth:`Reranker.observe` after each
    served list (after each block for batch rerankers, in order).
    """
    reranker.reset(context)
    timestamps = [q.timestamp for q in queries]
    has_time = bool(queries) and all(t is not None for t in timestamps)
    order = stream_order(len(queries), timestamps if has_time and (reranker.stateful or reranker.batch) else None)
    served: List[Optional[np.ndarray]] = [None] * len(queries)

    def checked(positions: Iterable[int], query: RerankQuery) -> np.ndarray:
        positions = np.asarray(positions, dtype=np.int64).reshape(-1)
        if len(positions) and (positions.min() < 0 or positions.max() >= len(query.candidates)):
            raise ValueError(
                f"{type(reranker).__name__} returned positions outside the {len(query.candidates)} candidates"
            )
        if len(np.unique(positions)) != len(positions):
            raise ValueError(f"{type(reranker).__name__} returned the same candidate twice")
        return positions[:n]

    if reranker.batch:
        size = max(1, int(block_size))
        for start in range(0, len(order), size):
            block = [queries[int(i)] for i in order[start : start + size]]
            results = reranker.rerank_batch(block, n)
            if len(results) != len(block):
                raise ValueError(
                    f"{type(reranker).__name__}.rerank_batch returned {len(results)} lists for {len(block)}"
                )
            for i, query, positions in zip(order[start : start + size], block, results):
                served[int(i)] = checked(positions, query)
                if reranker.stateful:
                    reranker.observe(query.candidates[served[int(i)]])
    else:
        for i in order:
            query = queries[int(i)]
            served[int(i)] = checked(reranker.rerank(query, n), query)
            if reranker.stateful:
                reranker.observe(query.candidates[served[int(i)]])
    return [s if s is not None else np.empty(0, dtype=np.int64) for s in served]


# ---------------------------------------------------------------------------
# Grids of configurations
# ---------------------------------------------------------------------------

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._=+-]+")


@dataclass
class RerankConfig:
    """One reranker configuration of a grid: a name, its family, the class path and its parameters."""

    name: str
    family: str
    reranker: str
    params: Dict[str, Any] = field(default_factory=dict)

    def build(self, task_dir: Optional[str] = None) -> Reranker:
        """A fresh reranker instance (so stateful rerankers never share state across configurations).

        ``"${task_dir}"`` in the parameters becomes ``task_dir`` (:func:`resolve_task_dir`).
        """
        return load_reranker(self.reranker, resolve_task_dir(self.params, task_dir))


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (dict, list, tuple)):
        import json

        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def _entry_configs(entry: Mapping[str, Any], position: int) -> List[RerankConfig]:
    import itertools

    unknown = set(entry) - {"reranker", "params", "name"}
    if unknown:
        raise ValueError(
            f"reranker grid entry {position}: unknown key(s) {sorted(unknown)} (use reranker, params, name)"
        )
    if "reranker" not in entry:
        raise ValueError(f"reranker grid entry {position}: missing 'reranker' (the dotted class path)")
    path = str(entry["reranker"])
    family = str(entry.get("name") or path.rsplit(".", 1)[-1])
    params = dict(entry.get("params") or {})
    # A list value is a list of values to try; a literal list parameter is written [[...]].
    varying = [k for k, v in params.items() if isinstance(v, (list, tuple))]
    for k in varying:
        if len(params[k]) == 0:
            raise ValueError(f"reranker grid entry {position}: parameter {k!r} has an empty list of values")
    out = []
    for values in itertools.product(*(params[k] for k in varying)) if varying else [()]:
        combo = dict(params)
        combo.update(zip(varying, values))
        suffix = "_".join(f"{k}={_format_value(combo[k])}" for k in varying)
        name = _SAFE_NAME.sub("-", f"{family}__{suffix}" if suffix else family).strip("-")
        out.append(RerankConfig(name=name, family=family, reranker=path, params=combo))
    return out


def expand_reranker_grid(spec: Mapping[str, Any], include_identity: bool = True) -> List[RerankConfig]:
    """Configurations of a reranker grid, the identity reference first.

    ``spec`` is either one entry (``{"reranker": ..., "params": {...}, "name": ...}``)
    or ``{"rerankers": [entry, ...]}``. Every list-valued parameter is a list of
    values to try, and an entry expands to the Cartesian product of its lists
    (write a literal list parameter as ``[[...]]``). Configuration names are
    ``<name or class>__<param>=<value>_...``; ``name`` is also the family the
    validation-based selection picks one configuration of.

    :raises ValueError: unknown keys, missing class path, empty value lists or duplicate names.
    """
    entries = spec.get("rerankers") if "rerankers" in spec else [spec]
    if not isinstance(entries, (list, tuple)) or not entries:
        raise ValueError("a reranker grid needs at least one entry ('rerankers' list or one 'reranker')")
    configs = [RerankConfig("identity", "identity", "mars_rec.reranking.IdentityReranker")] if include_identity else []
    for position, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"reranker grid entry {position} must be a mapping, got {type(entry).__name__}")
        configs.extend(_entry_configs(entry, position))
    names = [c.name for c in configs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"reranker grid: duplicate configuration names {duplicates}; give entries distinct 'name's")
    return configs


def parse_objective(text: str) -> tuple:
    """``"ndcg@10:max"`` → ``("ndcg@10", "max")``; the mode defaults to ``max``."""
    metric, _, mode = str(text).partition(":")
    metric, mode = metric.strip(), (mode.strip() or "max")
    if not metric or mode not in ("min", "max"):
        raise ValueError(f"objective {text!r} must be '<metric>[:min|max]', e.g. 'ndcg@10:max'")
    return metric, mode


def select_configurations(summary: Any, objective: str, constraint: str = "", select_on: str = "val") -> Any:
    """Per family, the configuration chosen on ``select_on`` and its rows on every split.

    ``summary`` is the grid's ``summary.csv`` (one row per split and configuration).
    Within each family, the configuration with the best ``objective`` among those
    satisfying ``constraint`` on the ``select_on`` split is chosen
    (:func:`mars_rec.selection.constrained_score`: when none is feasible, the
    closest one). Returns one row per family with ``config``, ``feasible``, the
    selection-split objective and constraint values, and the other splits' values
    prefixed with the split name (``test_ndcg@10``, ...).
    """
    import pandas as pd

    from mars_rec.selection import constrained_score, parse_constraints

    metric, mode = parse_objective(objective)
    constraints = parse_constraints(constraint)
    chosen_split = summary[summary["split"] == select_on]
    if chosen_split.empty:
        raise ValueError(f"the grid has no {select_on!r} rows to select on: evaluate that split too")
    for name in [metric] + [c.metric for c in constraints]:
        if name not in summary.columns:
            raise ValueError(f"{name!r} is not a column of the grid summary")
    rows = []
    for family, group in chosen_split.groupby("family", sort=False):
        scored = [
            (constrained_score(row.to_dict(), metric, mode, constraints), position)
            for position, (_, row) in enumerate(group.iterrows())
        ]
        (_, feasible), best = min(scored, key=lambda item: (item[0][0], item[1]))
        pick = group.iloc[best]
        out = {"family": family, "config": pick["config"], "selected_on": select_on, "feasible": feasible}
        for name in dict.fromkeys([metric] + [c.metric for c in constraints]):
            out[f"{select_on}_{name}"] = pick[name]
            for split in summary["split"].unique():
                if split == select_on:
                    continue
                other = summary[(summary["split"] == split) & (summary["config"] == pick["config"])]
                out[f"{split}_{name}"] = other[name].iloc[0] if len(other) else float("nan")
        rows.append(out)
    return pd.DataFrame(rows)


def load_reranker_grid(path: str, include_identity: bool = True) -> List[RerankConfig]:
    """:func:`expand_reranker_grid` of a ``.toml`` / ``.yaml`` / ``.json`` grid file."""
    from mars_rec.run_config import read_run_config

    return expand_reranker_grid(read_run_config(path), include_identity=include_identity)


__all__ = [
    "RerankConfig",
    "expand_reranker_grid",
    "parse_objective",
    "select_configurations",
    "load_reranker_grid",
    "RerankContext",
    "RerankQuery",
    "Reranker",
    "IdentityReranker",
    "MMRReranker",
    "ExposureControllerReranker",
    "load_reranker",
    "rerank_queries",
    "stream_order",
]
