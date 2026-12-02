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

Rerankers are referenced by dotted path, like models; the built-in ones are
deliberately small and domain-agnostic (the item columns they use are
parameters). Others belong in your project.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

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
    """

    n_items: int
    item_attributes: Dict[str, np.ndarray] = field(default_factory=dict)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    catalog: Optional[np.ndarray] = None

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
    """

    candidates: np.ndarray
    scores: np.ndarray
    user: Any = None
    timestamp: Optional[float] = None
    index: int = 0


class Reranker:
    """Base class: re-orders a query's candidates. Subclasses implement :meth:`rerank`.

    Constructor keyword arguments are the reranker's parameters
    (``--reranker-params``); keep them JSON-serialisable.
    """

    stateful: bool = False
    batch: bool = False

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

    Items belong to groups (one value of ``group_column`` per item; items without
    a value are left alone). The reranker keeps the exposure already served to
    each group (``1 / log2(rank + 1)`` per served position) and, for the next
    query, ranks by::

        rel(i) + strength · (w_g(i) − x_g(i))

    with ``rel`` the scores min-max normalised within the query, ``x`` the groups'
    share of the exposure served so far and ``w`` the target share. Groups below
    their target move up until the served exposure follows ``w``. Stateful: the
    evaluation replays queries in stream order and calls :meth:`observe`.

    :param group_column: Item column holding each item's group.
    :param target: ``"uniform"``, ``"catalog"`` (each group's share of the catalogue)
        or weights ``{group: weight}``.
    :param strength: Gain of the controller (0 = the model's order).
    """

    stateful = True

    def __init__(self, group_column: str, target: Any = "uniform", strength: float = 1.0) -> None:
        if strength < 0:
            raise ValueError(f"strength must be >= 0, got {strength}")
        self.group_column = group_column
        self.target = target
        self.strength = float(strength)

    def required_item_columns(self) -> List[str]:
        return [self.group_column]

    def reset(self, context: RerankContext) -> None:
        super().reset(context)
        values = context.attribute(self.group_column)
        known = [v is not None and not (isinstance(v, float) and np.isnan(v)) for v in values]
        labels = sorted({str(v) for v, k in zip(values, known) if k})
        if not labels:
            raise ValueError(f"ExposureControllerReranker: no item has a value in {self.group_column!r}")
        position = {label: g for g, label in enumerate(labels)}
        self._labels = labels
        self._item_group = np.array([position[str(v)] if k else -1 for v, k in zip(values, known)], dtype=np.int64)
        catalog = context.catalog if context.catalog is not None else np.arange(context.n_items)
        if isinstance(self.target, str) and self.target == "uniform":
            weights = np.ones(len(labels))
        elif isinstance(self.target, str) and self.target == "catalog":
            groups = self._item_group[catalog]
            weights = np.bincount(groups[groups >= 0], minlength=len(labels)).astype(np.float64)
        elif isinstance(self.target, Mapping):
            weights = np.array([float(self.target.get(label, 0.0)) for label in labels])
        else:
            raise ValueError(f"target must be 'uniform', 'catalog' or {{group: weight}}, got {self.target!r}")
        if weights.sum() <= 0:
            raise ValueError("the target weights must not all be zero")
        self._target = weights / weights.sum()
        self._exposure = np.zeros(len(labels))

    @property
    def exposure_share(self) -> np.ndarray:
        """Share of the exposure served so far per group (the target before anything is served)."""
        total = self._exposure.sum()
        return self._exposure / total if total > 0 else self._target.copy()

    def rerank(self, query: RerankQuery, n: int) -> np.ndarray:
        n = min(n, len(query.candidates))
        groups = self._item_group[np.asarray(query.candidates, dtype=np.int64)]
        error = self._target - self.exposure_share
        boost = np.where(groups >= 0, error[np.maximum(groups, 0)], 0.0)
        adjusted = _relevance(query.scores) + self.strength * boost
        return np.argsort(-adjusted, kind="stable")[:n]

    def observe(self, served_items: np.ndarray) -> None:
        groups = self._item_group[np.asarray(served_items, dtype=np.int64)]
        weights = 1.0 / np.log2(np.arange(len(groups)) + 2.0)
        keep = groups >= 0
        self._exposure += np.bincount(groups[keep], weights=weights[keep], minlength=len(self._labels))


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


__all__ = [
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
