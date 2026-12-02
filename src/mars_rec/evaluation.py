"""Offline top-k ranking evaluation, shared by every evaluation entry point.

Training (``SupervisedModelTraining`` after fit), ``mars-rec evaluate`` and
:func:`mars_rec.inference.run_evaluate` all go through this module, so the
protocol and the metric definitions cannot drift apart.

Protocol
--------

1. **Queries.** Only *positive* test rows are ground truth: rows whose
   ``output_column`` is ``> 0`` (a click, a label of 1, a positive rating).
   When the output column *is* the item column (next-item / CE models)
   every row is positive. Positive rows that share the same model context
   (user column plus every non-item input column) form one **query**, so a
   collaborative-filtering user with five held-out items is one query with
   five relevant items, while a sequential model gets one query per event
   (each row carries its own history). See :func:`build_ranking_queries`.
2. **Candidates.** Each query is scored against the whole catalog, unless
   the project restricts the pool (a per-row ``available_items`` slate or a
   ``CandidateProvider``). No negative sampling: sampled metrics can rank
   models differently from the exact ones (Krichene & Rendle, KDD 2020).
3. **Seen items.** Items the user already interacted with in train /
   validation are removed from the candidates. A held-out item that was
   also seen in training is removed from the relevant set (it can no longer
   be recommended); queries left without relevant items are dropped.
4. **Ties** are broken uniformly at random with a fixed seed, so a model
   cannot gain hits from the order in which candidates are listed.
5. **Aggregation.** Metrics are computed per query, averaged per user, then
   averaged over users, so heavy users do not dominate the result.

Metrics (``<name>@k``)
----------------------

Accuracy, with ``R`` the relevant set of a query and ``hits`` its top-k:

- ``hit_rate``  — 1 when at least one relevant item is in the top-k.
- ``precision`` — ``|hits| / k``.
- ``recall``    — ``|hits| / |R|``.
- ``ndcg``      — binary-relevance DCG over the ideal DCG of ``min(|R|, k)`` hits.
- ``mrr``       — reciprocal rank of the first relevant item.
- ``map``       — average precision truncated at k, normalised by ``min(|R|, k)``.

Beyond accuracy, over every query's top-k list:

- ``coverage``       — fraction of the catalog recommended at least once.
- ``gini``           — Gini index of how often each catalog item is
  recommended (0 = perfectly even exposure, 1 = one item gets everything).
- ``avg_popularity`` — mean training popularity (number of users with a
  positive interaction) of the recommended items (ARP).
- ``novelty``        — mean self-information ``-log2(pop / n_users)`` of the
  recommended items; higher means less popular, more novel items.

The two popularity metrics need training interactions and are omitted when
none are available. :func:`evaluate_rankings` also scores a
**most-popular baseline** on the same queries and candidates, which gives
the model's numbers a reference point.

Confidence intervals
--------------------

With ``n_bootstrap > 0``, :func:`evaluate_rankings` adds percentile
confidence intervals for every per-user metric (accuracy, ``avg_popularity``,
``novelty``) by resampling **users** with replacement
(:func:`paired_bootstrap_ci`). Model and baseline are resampled with the
same users, so the interval of their difference accounts for the users
both find easy or hard. ``coverage`` and ``gini`` describe the whole set of
lists, not a user, and get no interval.

ROC-AUC
-------

:func:`compute_roc_auc` scores the model's raw outputs over the test rows
(positives *and* negatives): binary ROC-AUC for one score per row, macro
one-vs-rest ROC-AUC over softmax probabilities for ``[N, C]`` logits.
"""

from __future__ import annotations
import ast
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_KS: Tuple[int, ...] = (5, 10, 20)

ACCURACY_METRICS: Tuple[str, ...] = ("ndcg", "hit_rate", "precision", "recall", "mrr", "map")
POPULARITY_METRICS: Tuple[str, ...] = ("avg_popularity", "novelty")


def ranking_metric_names(ks: Iterable[int] = DEFAULT_KS, with_popularity: bool = True) -> List[str]:
    """Every key :func:`compute_ranking_metrics` returns for ``ks``."""
    names = list(ACCURACY_METRICS) + ["coverage", "gini"]
    if with_popularity:
        names += list(POPULARITY_METRICS)
    return [f"{name}@{k}" for k in sorted(set(ks)) for name in names]


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


@dataclass
class RankingQueries:
    """Test rows grouped into ranking queries.

    :ivar positions: Positional index (``df.iloc``) of each query's context row.
    :ivar relevant: Distinct relevant item indices of each query.
    :ivar users: User index of each query (per-user averaging and seen-item lookup).
    :ivar n_rows: Rows in the evaluated frame.
    :ivar n_positive_rows: Rows that count as ground truth.
    """

    positions: np.ndarray
    relevant: List[np.ndarray]
    users: np.ndarray
    n_rows: int = 0
    n_positive_rows: int = 0

    def __len__(self) -> int:
        return len(self.positions)

    def subset(self, keep: np.ndarray) -> "RankingQueries":
        """Return the queries at ``keep`` (positions into this object)."""
        keep = np.asarray(keep, dtype=np.int64)
        return RankingQueries(
            positions=self.positions[keep],
            relevant=[self.relevant[i] for i in keep],
            users=self.users[keep],
            n_rows=self.n_rows,
            n_positive_rows=self.n_positive_rows,
        )

    def sample(self, n: Optional[int], seed: int = 0) -> "RankingQueries":
        """Return at most ``n`` queries drawn uniformly without replacement."""
        if not n or len(self) <= n:
            return self
        keep = np.sort(np.random.default_rng(seed).choice(len(self), size=n, replace=False))
        return self.subset(keep)


def _hashable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return tuple(value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    return value


def positive_mask(df: pd.DataFrame, item_column: str, output_column: str) -> np.ndarray:
    """Rows that count as ground truth: ``output > 0``, or every row for item-valued targets."""
    if output_column == item_column or output_column not in df.columns:
        return np.ones(len(df), dtype=bool)
    values = pd.to_numeric(df[output_column], errors="coerce").to_numpy(dtype=np.float64)
    return np.nan_to_num(values, nan=0.0) > 0


def build_ranking_queries(
    df: pd.DataFrame,
    user_column: str,
    item_column: str,
    output_column: str,
    context_columns: Sequence[str] = (),
) -> RankingQueries:
    """Group the positive rows of an *indexed* frame into ranking queries.

    Rows with equal values in ``user_column`` and every ``context_columns``
    get the same model input apart from the item, hence the same ranking:
    they form one query whose relevant set is the union of their items.

    :param df: Framework-indexed test frame (item / user columns are int indices).
    :param user_column: The user column (always part of the grouping key).
    :param item_column: Column whose value is the relevant item. For
        next-item models this is the output column.
    :param output_column: Target column, used to keep only positive rows.
    :param context_columns: Other columns that define the model context.
        Leave out columns that are rewritten per candidate (item features).
    """
    positive = positive_mask(df, item_column, output_column)
    pos_idx = np.flatnonzero(positive)
    if len(pos_idx) == 0:
        empty = np.empty(0, dtype=np.int64)
        return RankingQueries(empty, [], empty, n_rows=len(df), n_positive_rows=0)

    key_columns = [user_column] + [
        c for c in context_columns if c in df.columns and c not in (user_column, item_column)
    ]
    keys = pd.DataFrame(
        {
            str(i): (df[c].iloc[pos_idx].map(_hashable) if df[c].dtype == object else df[c].iloc[pos_idx])
            for i, c in enumerate(key_columns)
        }
    ).reset_index(drop=True)
    group_ids = keys.groupby(list(keys.columns), sort=False, dropna=False).ngroup().to_numpy()

    items = pd.to_numeric(df[item_column].iloc[pos_idx], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    users = pd.to_numeric(df[user_column].iloc[pos_idx], errors="coerce").fillna(0).to_numpy(dtype=np.int64)

    order = np.argsort(group_ids, kind="stable")
    sorted_groups = group_ids[order]
    starts = np.flatnonzero(np.r_[True, sorted_groups[1:] != sorted_groups[:-1]])
    ends = np.r_[starts[1:], len(order)]

    # Keep queries in the order their first row appears in ``df``.
    first_rows = order[starts]
    query_order = np.argsort(first_rows, kind="stable")

    positions, relevant, query_users = [], [], []
    for q in query_order:
        members = order[starts[q] : ends[q]]
        positions.append(pos_idx[members[0]])
        relevant.append(np.unique(items[members]))
        query_users.append(users[members[0]])

    return RankingQueries(
        positions=np.asarray(positions, dtype=np.int64),
        relevant=relevant,
        users=np.asarray(query_users, dtype=np.int64),
        n_rows=len(df),
        n_positive_rows=len(pos_idx),
    )


# ---------------------------------------------------------------------------
# Interaction history (seen items, popularity)
# ---------------------------------------------------------------------------


@dataclass
class InteractionHistory:
    """What the model saw in training, used to exclude seen items and measure popularity.

    :ivar seen: ``{user_idx: sorted item indices}`` the user interacted with.
    :ivar popularity: ``popularity[item_idx]`` = users with a positive interaction.
    :ivar n_users: Users with at least one positive interaction.
    """

    seen: Dict[int, np.ndarray] = field(default_factory=dict)
    popularity: Optional[np.ndarray] = None
    n_users: int = 0

    @classmethod
    def from_interactions(
        cls,
        users: np.ndarray,
        items: np.ndarray,
        positive: np.ndarray,
        n_items: int,
    ) -> "InteractionHistory":
        """Build from parallel arrays of indexed ``(user, item)`` pairs.

        :param users: User index per interaction.
        :param items: Item index per interaction.
        :param positive: Whether each interaction is positive (feeds popularity).
        :param n_items: Size of the item index space (``max index + 1``).
        """
        users = np.asarray(users, dtype=np.int64)
        items = np.asarray(items, dtype=np.int64)
        positive = np.asarray(positive, dtype=bool)

        pairs = pd.DataFrame({"u": users, "i": items}).drop_duplicates()
        seen = {int(u): np.sort(g.to_numpy(dtype=np.int64)) for u, g in pairs.groupby("u")["i"]}

        pos_pairs = pd.DataFrame({"u": users[positive], "i": items[positive]}).drop_duplicates()
        popularity = np.zeros(int(n_items), dtype=np.float64)
        counts = pos_pairs["i"].value_counts()
        in_range = counts.index.to_numpy() < n_items
        popularity[counts.index.to_numpy()[in_range]] = counts.to_numpy()[in_range]
        return cls(seen=seen, popularity=popularity, n_users=int(pos_pairs["u"].nunique()))


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def rank_candidates(
    scores: np.ndarray,
    candidates: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Top-``k`` ``(items, scores)`` by descending score, ties broken at random.

    NaN scores rank last.
    """
    scores = np.asarray(scores, dtype=np.float64)
    candidates = np.asarray(candidates, dtype=np.int64)
    if len(candidates) == 0 or k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    keyed = np.where(np.isnan(scores), -np.inf, scores)
    order = np.lexsort((rng.random(len(candidates)), -keyed))[:k]
    return candidates[order], scores[order]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _gini(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0 or len(counts) == 0:
        return 0.0
    x = np.sort(counts)
    n = len(x)
    index = np.arange(1, n + 1)
    return float(((2 * index - n - 1) * x).sum() / (n * total))


def _user_values(values: np.ndarray, users: Optional[np.ndarray]) -> np.ndarray:
    """One value per user (mean over that user's queries, users in sorted order); per query without ``users``."""
    if users is None or len(values) == 0:
        return np.asarray(values, dtype=np.float64)
    return pd.Series(values).groupby(users).mean().to_numpy(dtype=np.float64)


def _user_mean(values: np.ndarray, users: Optional[np.ndarray]) -> float:
    if len(values) == 0:
        return 0.0
    if users is None:
        return float(values.mean())
    return float(pd.Series(values).groupby(users).mean().mean())


def compute_ranking_metrics(
    ranked: Sequence[np.ndarray],
    relevant: Sequence[np.ndarray],
    ks: Iterable[int] = DEFAULT_KS,
    users: Optional[np.ndarray] = None,
    n_catalog_items: Optional[int] = None,
    item_popularity: Optional[np.ndarray] = None,
    n_popularity_users: int = 0,
    per_user: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, float]:
    """Accuracy and beyond-accuracy metrics for top-k lists (see module docstring).

    :param ranked: Recommended item indices per query, best first (at least ``max(ks)`` long when possible).
    :param relevant: Relevant item indices per query.
    :param ks: Cutoffs.
    :param users: User per query. When given, metrics are averaged per user first.
    :param n_catalog_items: Catalog size for ``coverage`` / ``gini``; defaults to the distinct recommended items.
    :param item_popularity: ``popularity[item_idx]``; enables ``avg_popularity`` and ``novelty``.
    :param n_popularity_users: Normaliser for ``novelty`` (users behind ``item_popularity``).
    :param per_user: When given, filled with one array per per-user metric (``"ndcg@10"``,
        ...; not ``coverage`` / ``gini``): the value of each user, users in sorted order
        (one value per query without ``users``). The metric is the mean of that array.
    :returns: ``{"<metric>@<k>": value}``. Empty when there are no queries.
    """
    if len(ranked) != len(relevant):
        raise ValueError(f"ranked ({len(ranked)}) and relevant ({len(relevant)}) must have the same length")
    if len(ranked) == 0:
        return {}
    ks = sorted(set(int(k) for k in ks))
    max_k = ks[-1]
    n_queries = len(ranked)
    users = None if users is None else np.asarray(users)

    # hits[q, j] = 1 when the item at rank j+1 of query q is relevant.
    hits = np.zeros((n_queries, max_k), dtype=np.float64)
    n_relevant = np.zeros(n_queries, dtype=np.float64)
    top = np.full((n_queries, max_k), -1, dtype=np.int64)
    for q, (items, rel) in enumerate(zip(ranked, relevant)):
        items = np.asarray(items, dtype=np.int64)[:max_k]
        top[q, : len(items)] = items
        hits[q, : len(items)] = np.isin(items, rel)
        n_relevant[q] = len(rel)
    n_relevant = np.maximum(n_relevant, 1.0)

    positions = np.arange(1, max_k + 1, dtype=np.float64)
    discounts = 1.0 / np.log2(positions + 1)
    ideal_dcg = np.cumsum(discounts)
    cum_hits = np.cumsum(hits, axis=1)
    precision_at_rank = cum_hits / positions

    if item_popularity is not None:
        pop = np.asarray(item_popularity, dtype=np.float64)
        safe_top = np.where((top >= 0) & (top < len(pop)), top, 0)
        top_pop = np.where(top >= 0, pop[safe_top], np.nan)
        denom = max(int(n_popularity_users), 1)
        top_novelty = np.where(top >= 0, -np.log2(np.maximum(top_pop, 1.0) / denom), np.nan)

    results: Dict[str, float] = {}

    def put(name: str, values: np.ndarray) -> None:
        results[name] = _user_mean(values, users)
        if per_user is not None:
            per_user[name] = _user_values(values, users)

    for k in ks:
        h = hits[:, :k]
        n_hits = h.sum(axis=1)
        ideal_k = np.minimum(n_relevant, k).astype(np.int64)

        dcg = (h * discounts[:k]).sum(axis=1)
        first = np.where(n_hits > 0, h.argmax(axis=1) + 1, 0)
        rr = np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0)
        ap = (precision_at_rank[:, :k] * h).sum(axis=1) / ideal_k

        put(f"ndcg@{k}", dcg / ideal_dcg[ideal_k - 1])
        put(f"hit_rate@{k}", (n_hits > 0).astype(np.float64))
        put(f"precision@{k}", n_hits / k)
        put(f"recall@{k}", n_hits / n_relevant)
        put(f"mrr@{k}", rr)
        put(f"map@{k}", ap)

        top_k = top[:, :k]
        recommended = top_k[top_k >= 0]
        _, exposure = np.unique(recommended, return_counts=True)
        catalog = max(int(n_catalog_items or 0), len(exposure), 1)
        results[f"coverage@{k}"] = float(len(exposure) / catalog)
        results[f"gini@{k}"] = _gini(np.concatenate([exposure, np.zeros(catalog - len(exposure))]))

        if item_popularity is not None:
            put(f"avg_popularity@{k}", np.nan_to_num(np.nanmean(top_pop[:, :k], axis=1)))
            put(f"novelty@{k}", np.nan_to_num(np.nanmean(top_novelty[:, :k], axis=1)))

    return results


def paired_bootstrap_ci(
    model: Dict[str, np.ndarray],
    baseline: Optional[Dict[str, np.ndarray]] = None,
    n_resamples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> Dict[str, Dict[str, List[float]]]:
    """Percentile bootstrap intervals of per-user metrics, paired between model and baseline.

    Each resample draws users with replacement and uses the **same** users for
    the model and the baseline, so the interval of their difference is paired.

    :param model: ``{"<metric>@<k>": values}``, one value per user (see
        ``compute_ranking_metrics(per_user=...)``); all arrays share the user order.
    :param baseline: The baseline's arrays for the same users (optional).
    :param n_resamples: Bootstrap resamples.
    :param level: Confidence level, e.g. ``0.95``.
    :param seed: Seed of the resampling (its own generator; global RNGs are untouched).
    :returns: ``{"<metric>@<k>": {"model": [lo, hi], "baseline": [lo, hi],
        "difference": [lo, hi], "relative_difference": [lo, hi]}}``. Baseline entries
        appear when ``baseline`` has the metric; ``relative_difference`` (model / baseline - 1)
        when the baseline is positive in every resample. Empty with fewer than 2 users.
    """
    keys = [k for k, v in model.items() if len(v) >= 2]
    if not keys or n_resamples <= 0:
        return {}
    n_users = len(model[keys[0]])
    keys = [k for k in keys if len(model[k]) == n_users]
    paired = [k for k in keys if baseline is not None and k in baseline and len(baseline[k]) == n_users]

    values = np.vstack([model[k] for k in keys] + [baseline[k] for k in paired])  # [metrics, users]
    means = np.empty((values.shape[0], n_resamples))
    rng = np.random.default_rng(seed)
    chunk = max(1, min(n_resamples, 4_000_000 // n_users))
    for start in range(0, n_resamples, chunk):
        size = min(chunk, n_resamples - start)
        counts = rng.multinomial(n_users, np.full(n_users, 1.0 / n_users), size=size)  # [size, users]
        means[:, start : start + size] = values @ counts.T / n_users

    tail = (1.0 - level) / 2.0 * 100.0

    def interval(samples: np.ndarray) -> List[float]:
        lo, hi = np.percentile(samples, [tail, 100.0 - tail])
        return [float(lo), float(hi)]

    out: Dict[str, Dict[str, List[float]]] = {}
    for i, key in enumerate(keys):
        out[key] = {"model": interval(means[i])}
    for j, key in enumerate(paired):
        m, b = means[keys.index(key)], means[len(keys) + j]
        out[key]["baseline"] = interval(b)
        out[key]["difference"] = interval(m - b)
        if np.all(b > 0):
            out[key]["relative_difference"] = interval(m / b - 1.0)
    return out


# ---------------------------------------------------------------------------
# Item-group exposure fairness
# ---------------------------------------------------------------------------

# Smoothing of empty shares inside logarithms (KL, NDKL, skew): log(0) would be -inf.
GROUP_EPS = 1e-6
GROUP_TARGETS = ("uniform", "catalog")
GROUP_METRIC_PREFIXES = (
    "group_share_",
    "exposure_",
    "min_share_ratio@",
    "ndkl@",
    "min_skew@",
    "max_skew@",
    "rsp@",
    "reo@",
    "recall_g",
    "recall_min@",
)


def is_group_metric(name: str) -> bool:
    """Whether ``name`` is one of :func:`compute_group_exposure_metrics`' metrics."""
    return name.startswith(GROUP_METRIC_PREFIXES)


#: Group metrics where lower is better (distance to the target exposure) / higher is better.
GROUP_LOWER_IS_BETTER = ("exposure_tv@", "exposure_kl@", "exposure_js@", "ndkl@", "max_skew@", "rsp@", "reo@")
GROUP_HIGHER_IS_BETTER = ("min_share_ratio@", "min_skew@", "recall_min@")


def group_metric_direction(name: str) -> Optional[str]:
    """``"min"`` / ``"max"`` for a group metric with a better direction, ``None`` otherwise (shares, per-group recall)."""
    if name.startswith(GROUP_LOWER_IS_BETTER):
        return "min"
    if name.startswith(GROUP_HIGHER_IS_BETTER):
        return "max"
    return None


POSITION_WEIGHTS = ("uniform", "dcg")


@dataclass
class ItemGroups:
    """Item → group assignment and the target exposure distribution over the groups.

    :ivar membership: ``[n_items, G]`` 0/1 matrix indexed by item index. One 1 per row for a
        single-label assignment, several for multi-label (an item counts for each of its
        groups), none for an item without a group.
    :ivar labels: Name of each group (used in the metric names ``group_share_<label>@k``).
    :ivar target: ``[G]`` target share of each group, summing to 1.
    :ivar position_weight: Exposure of rank ``r``: ``"uniform"`` (1 inside the top-k) or
        ``"dcg"`` (``1 / log2(r + 1)``). Used by the share metrics (not by RSP / REO /
        per-group recall, which count recommendations).
    """

    membership: np.ndarray
    labels: List[str]
    target: np.ndarray
    position_weight: str = "uniform"

    @classmethod
    def from_assignment(
        cls,
        group: Optional[np.ndarray] = None,
        membership: Optional[np.ndarray] = None,
        labels: Optional[Sequence[Any]] = None,
        target: Any = "uniform",
        catalog: Optional[np.ndarray] = None,
        position_weight: str = "uniform",
    ) -> "ItemGroups":
        """Build from ``group[item_idx] -> int`` (``-1`` = no group) or a ``[n_items, G]`` membership.

        :param group: Single-label assignment (integers ``0..G-1``, ``-1`` for none).
        :param membership: Multi-label 0/1 matrix (instead of ``group``).
        :param labels: Group names; defaults to ``"0".."G-1"``.
        :param target: ``"uniform"``, ``"catalog"`` (each group's share of the catalogue
            memberships) or explicit weights (sequence of length ``G``, or ``{label: weight}``),
            normalised to sum to 1.
        :param catalog: Item indices of the catalogue, for ``target="catalog"`` (default: every row).
        :param position_weight: ``"uniform"`` or ``"dcg"``.
        """
        if (group is None) == (membership is None):
            raise ValueError("give exactly one of group and membership")
        if membership is None:
            group = np.asarray(group, dtype=np.int64)
            n_groups = int(group.max()) + 1 if len(group) and group.max() >= 0 else 0
            membership = np.zeros((len(group), n_groups), dtype=np.float64)
            assigned = group >= 0
            membership[np.flatnonzero(assigned), group[assigned]] = 1.0
        membership = (np.asarray(membership, dtype=np.float64) > 0).astype(np.float64)
        n_groups = membership.shape[1]
        if n_groups == 0:
            raise ValueError("the item group assignment has no group")
        labels = [str(v) for v in (labels if labels is not None else range(n_groups))]
        if len(labels) != n_groups:
            raise ValueError(f"{len(labels)} labels for {n_groups} groups")
        if position_weight not in POSITION_WEIGHTS:
            raise ValueError(f"position_weight must be one of {POSITION_WEIGHTS}, got {position_weight!r}")
        return cls(membership, labels, resolve_group_target(target, membership, labels, catalog), position_weight)

    @classmethod
    def from_values(
        cls,
        values: Sequence[Any],
        target: Any = "uniform",
        catalog: Optional[np.ndarray] = None,
        position_weight: str = "uniform",
    ) -> "ItemGroups":
        """Build from one raw value per item index (:func:`parse_group_labels` for each).

        The single parser of item groups: the evaluation's exposure metrics and the
        group-aware rerankers both use it, so labels (sorted raw values), multi-label
        membership and the ``catalog`` target are identical.

        :param values: ``values[item_idx]``: the item's group value(s); ``None`` = no group.
        :param target: See :meth:`from_assignment`.
        :param catalog: See :meth:`from_assignment`.
        :param position_weight: See :meth:`from_assignment`.
        """
        per_item = [parse_group_labels(v) for v in values]
        labels = sorted({label for item_labels in per_item for label in item_labels})
        if not labels:
            raise ValueError("no item has a group value")
        position = {label: g for g, label in enumerate(labels)}
        membership = np.zeros((len(per_item), len(labels)), dtype=np.float64)
        for idx, item_labels in enumerate(per_item):
            if item_labels:
                membership[idx, [position[label] for label in item_labels]] = 1.0
        return cls.from_assignment(
            membership=membership, labels=labels, target=target, catalog=catalog, position_weight=position_weight
        )


def parse_group_labels(value: Any) -> List[str]:
    """Group labels of one item's raw value: ``[]`` when missing, several for a list.

    A list / tuple / array, or a string holding a Python list (``"['SciFi', 'Horror']"``),
    gives one label per element (multi-label membership); any other value gives
    ``[str(value)]``. ``None`` and NaN give ``[]`` (no group).
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str) and value.lstrip().startswith("[") and value.rstrip().endswith("]"):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(dict.fromkeys(str(v) for v in value))
    return [str(value)]


def resolve_group_target(
    target: Any, membership: np.ndarray, labels: Sequence[str], catalog: Optional[np.ndarray] = None
) -> np.ndarray:
    """Target share of each group (see :meth:`ItemGroups.from_assignment`), summing to 1."""
    n_groups = membership.shape[1]
    if isinstance(target, str) and target == "uniform":
        weights = np.ones(n_groups)
    elif isinstance(target, str) and target == "catalog":
        rows = membership if catalog is None else membership[np.asarray(catalog, dtype=np.int64)]
        weights = rows.sum(axis=0)
    elif isinstance(target, Mapping):
        unknown = set(map(str, target)) - set(labels)
        if unknown:
            raise ValueError(f"target weights for unknown group(s) {sorted(unknown)}; groups: {list(labels)}")
        by_label = {str(k): float(v) for k, v in target.items()}
        weights = np.array([by_label.get(label, 0.0) for label in labels])
    elif isinstance(target, str):
        raise ValueError(f"target must be one of {GROUP_TARGETS} or explicit weights, got {target!r}")
    else:
        weights = np.asarray(target, dtype=np.float64)
        if weights.shape != (n_groups,):
            raise ValueError(f"target has {weights.size} weights for {n_groups} groups")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("target weights must be non-negative and not all zero")
    return weights / weights.sum()


def _kl(p: np.ndarray, q: np.ndarray, axis: int = -1) -> np.ndarray:
    """KL(p ‖ q) in nats, with ``0 log 0 = 0`` and empty ``q`` smoothed by :data:`GROUP_EPS`."""
    ratio = np.where(p > 0, p / np.maximum(q, GROUP_EPS), 1.0)
    return np.sum(np.where(p > 0, p * np.log(ratio), 0.0), axis=axis)


def _std_over_mean(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if len(values) < 2 or values.mean() <= 0:
        return float("nan")
    return float(values.std() / values.mean())


def group_candidate_counts(candidates: Sequence[np.ndarray], membership: np.ndarray) -> np.ndarray:
    """``[n_queries, G]`` candidate items per group of each query (arrays reused across queries are counted once)."""
    out = np.zeros((len(candidates), membership.shape[1]))
    cache: Dict[int, np.ndarray] = {}
    for q, cand in enumerate(candidates):
        key = id(cand)
        if key not in cache:
            cand = np.asarray(cand, dtype=np.int64)
            cache[key] = membership[cand[(cand >= 0) & (cand < len(membership))]].sum(axis=0)
        out[q] = cache[key]
    return out


def compute_group_exposure_metrics(
    ranked: Sequence[np.ndarray],
    relevant: Sequence[np.ndarray],
    groups: ItemGroups,
    ks: Iterable[int] = DEFAULT_KS,
    candidates: Optional[Sequence[np.ndarray]] = None,
    candidate_counts: Optional[np.ndarray] = None,
    users: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Item-group exposure fairness of top-k lists (see ``docs/concepts/evaluation.md``).

    With ``x`` the groups' share of the exposure pooled over every list
    (position-weighted by ``groups.position_weight``) and ``w`` the target:

    - ``group_share_<g>@k`` — ``x_g``.
    - ``exposure_tv@k`` — total variation ``½‖x − w‖₁``.
    - ``exposure_kl@k`` — ``KL(w ‖ x)`` (nats; empty shares smoothed by :data:`GROUP_EPS`).
    - ``exposure_js@k`` — Jensen–Shannon divergence of ``x`` and ``w`` (base 2, in ``[0, 1]``).
    - ``min_share_ratio@k`` — ``min_g x_g / w_g`` over groups with ``w_g > 0`` (1 = every group
      gets at least its target).

    Per list, averaged like the accuracy metrics (per user first when ``users`` is given),
    following Geyik et al. (KDD 2019), with ``p`` the list's group shares:

    - ``ndkl@k`` — ``Σ_i KL(p_{top-i} ‖ w) / log2(i + 1)`` over ``i = 1..k``, divided by ``Σ_i 1 / log2(i + 1)``.
    - ``min_skew@k`` / ``max_skew@k`` — ``min_g`` / ``max_g`` of ``log(p_g / w_g)`` (``p_g`` smoothed by
      :data:`GROUP_EPS`), over groups with ``w_g > 0``.

    Recommendation rates per group (Zhu et al., SIGIR 2020), counting every
    (list, item, group) membership:

    - ``rsp@k`` — ranking statistical parity: std / mean over groups of
      ``P(rec@k | g)`` = recommended items of g / candidate items of g. Needs ``candidates``
      or ``candidate_counts``.
    - ``reo@k`` — ranking equal opportunity: std / mean over groups of
      ``P(rec@k | g, relevant)`` = relevant items of g in the top-k / relevant items of g.
    - ``recall_g<g>@k`` — that per-group recall; ``recall_min@k`` its minimum.

    Groups without candidates (RSP) or without relevant items (REO, recall) are left out of
    the std / mean; their ``recall_g`` is ``nan``. A metric with nothing to average is ``nan``.

    :param ranked: Recommended item indices per list, best first.
    :param relevant: Relevant item indices per list.
    :param groups: Item groups and target.
    :param ks: Cutoffs.
    :param candidates: Candidate item indices per list (for RSP).
    :param candidate_counts: ``[n_lists, G]`` candidates per group, instead of ``candidates``.
    :param users: User per list: per-list metrics are averaged per user first.
    """
    if len(ranked) != len(relevant):
        raise ValueError(f"ranked ({len(ranked)}) and relevant ({len(relevant)}) must have the same length")
    if len(ranked) == 0:
        return {}
    ks = sorted(set(int(k) for k in ks))
    max_k = ks[-1]
    member = groups.membership
    n_items, n_groups = member.shape
    target = groups.target
    users = None if users is None else np.asarray(users)
    if candidate_counts is None and candidates is not None:
        candidate_counts = group_candidate_counts(candidates, member)

    n_lists = len(ranked)
    top = np.full((n_lists, max_k), -1, dtype=np.int64)
    hits = np.zeros((n_lists, max_k))
    relevant_counts = np.zeros((n_lists, n_groups))
    for q, (items, rel) in enumerate(zip(ranked, relevant)):
        items = np.asarray(items, dtype=np.int64)[:max_k]
        top[q, : len(items)] = items
        hits[q, : len(items)] = np.isin(items, rel)
        rel = np.asarray(rel, dtype=np.int64)
        relevant_counts[q] = member[rel[(rel >= 0) & (rel < n_items)]].sum(axis=0)
    valid = (top >= 0) & (top < n_items)
    top_member = np.where(valid[..., None], member[np.where(valid, top, 0)], 0.0)  # [lists, k, G]

    positions = np.arange(1, max_k + 1, dtype=np.float64)
    discounts = 1.0 / np.log2(positions + 1)
    rank_weight = discounts if groups.position_weight == "dcg" else np.ones(max_k)
    cum_member = np.cumsum(top_member, axis=1)  # memberships in the top-i
    has_target = target > 0
    log_target = np.log(np.where(has_target, target, 1.0))

    results: Dict[str, float] = {}
    for k in ks:
        exposure = (top_member[:, :k] * rank_weight[:k, None]).sum(axis=(0, 1))
        total = exposure.sum()
        x = exposure / total if total > 0 else np.full(n_groups, np.nan)
        for label, share in zip(groups.labels, x):
            results[f"group_share_{label}@{k}"] = float(share)
        if total > 0:
            m = 0.5 * (x + target)
            results[f"exposure_tv@{k}"] = float(0.5 * np.abs(x - target).sum())
            results[f"exposure_kl@{k}"] = float(_kl(target, x))
            results[f"exposure_js@{k}"] = float(0.5 * (_kl(x, m) + _kl(target, m)) / np.log(2))
            results[f"min_share_ratio@{k}"] = float(np.min(x[has_target] / target[has_target]))
        else:
            for name in ("exposure_tv", "exposure_kl", "exposure_js", "min_share_ratio"):
                results[f"{name}@{k}"] = float("nan")

        # Per list: NDKL over the prefixes, skew of the top-k.
        prefix = cum_member[:, :k]  # [lists, k, G]
        prefix_total = prefix.sum(axis=2, keepdims=True)
        dist = np.divide(prefix, prefix_total, out=np.zeros_like(prefix), where=prefix_total > 0)
        kl_prefix = _kl(dist, np.broadcast_to(target, dist.shape))  # [lists, k]
        defined = prefix_total[..., 0] > 0
        z = np.where(defined, discounts[:k], 0.0)
        ndkl = np.divide(
            (kl_prefix * z).sum(axis=1), z.sum(axis=1), out=np.full(n_lists, np.nan), where=z.sum(axis=1) > 0
        )
        p = dist[:, -1, :]
        skew = np.log(np.maximum(p[:, has_target], GROUP_EPS)) - log_target[has_target]
        has_items = defined[:, -1]
        for name, values in (("ndkl", ndkl), ("min_skew", skew.min(axis=1)), ("max_skew", skew.max(axis=1))):
            values = np.where(has_items, values, np.nan)
            keep = np.isfinite(values)
            results[f"{name}@{k}"] = (
                _user_mean(values[keep], None if users is None else users[keep]) if keep.any() else float("nan")
            )

        # Recommendation rates per group.
        recommended = top_member[:, :k].sum(axis=(0, 1))
        if candidate_counts is not None:
            per_group = np.asarray(candidate_counts).sum(axis=0)
            rate = np.divide(recommended, per_group, out=np.full(n_groups, np.nan), where=per_group > 0)
            results[f"rsp@{k}"] = _std_over_mean(rate)
        rel_total = relevant_counts.sum(axis=0)
        rel_hits = (top_member[:, :k] * hits[:, :k, None]).sum(axis=(0, 1))
        recall = np.divide(rel_hits, rel_total, out=np.full(n_groups, np.nan), where=rel_total > 0)
        for label, value in zip(groups.labels, recall):
            results[f"recall_g{label}@{k}"] = float(value)
        results[f"recall_min@{k}"] = float(np.nanmin(recall)) if np.isfinite(recall).any() else float("nan")
        results[f"reo@{k}"] = _std_over_mean(recall)
    return results


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------


@dataclass
class RankingResult:
    """Output of :func:`evaluate_rankings`.

    :ivar metrics: The model's metrics.
    :ivar baseline_metrics: Most-popular baseline on the same queries (empty without history).
    :ivar protocol: How the evaluation was run (persisted next to the metrics).
    :ivar queries: The queries that were evaluated (after dropping empty ones).
    :ivar top_items: Model top-``max(ks)`` item indices per evaluated query.
    :ivar top_scores: Scores of ``top_items``.
    :ivar n_candidates: Candidates ranked per evaluated query (after removing seen items).
    :ivar confidence_intervals: :func:`paired_bootstrap_ci` of the model vs the baseline
        (empty unless ``n_bootstrap > 0``).
    :ivar relevant_scores: Model score of every relevant candidate.
    :ivar other_scores: Model scores of the other candidates, a uniform sample (with
        replacement) of at most ``score_sample_size`` (seen items excluded, as in the ranking).
    :ivar per_query: ``{"<metric>@<k>": values}``, one value per evaluated query (aligned with
        :attr:`queries`), for the metrics in :data:`PER_QUERY_METRICS`. Averaging them per user
        gives :attr:`metrics`; paired tests between runs use them (:mod:`mars_rec.stats`).
    """

    metrics: Dict[str, float]
    baseline_metrics: Dict[str, float]
    protocol: Dict[str, Any]
    queries: RankingQueries
    top_items: List[np.ndarray]
    top_scores: List[np.ndarray]
    n_candidates: np.ndarray
    confidence_intervals: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)
    relevant_scores: np.ndarray = field(default_factory=lambda: np.empty(0))
    other_scores: np.ndarray = field(default_factory=lambda: np.empty(0))
    per_query: Dict[str, np.ndarray] = field(default_factory=dict)


# Accuracy metrics defined per query (kept per query in RankingResult.per_query).
PER_QUERY_METRICS = ("ndcg", "hit_rate", "recall", "precision", "mrr", "map")


def evaluate_rankings(
    queries: RankingQueries,
    scores: Sequence[Any],
    candidates: Sequence[np.ndarray],
    ks: Iterable[int] = DEFAULT_KS,
    history: Optional[InteractionHistory] = None,
    n_catalog_items: Optional[int] = None,
    candidate_source: str = "full_catalog",
    seed: int = 0,
    n_bootstrap: int = 0,
    score_sample_size: int = 200_000,
    reranker: Optional[Any] = None,
    rerank_context: Optional[Any] = None,
    rerank_depth: int = 100,
    rerank_block_size: int = 64,
    timestamps: Optional[Sequence[Optional[float]]] = None,
    groups: Optional[ItemGroups] = None,
) -> RankingResult:
    """Rank every query's candidates and compute model + baseline metrics.

    :param queries: Queries, aligned with ``scores`` / ``candidates``.
    :param scores: Model score per candidate, one 1-D array (or tensor) per query.
    :param candidates: Candidate item indices per query.
    :param ks: Cutoffs.
    :param history: Training interactions. Enables seen-item exclusion,
        the popularity metrics and the most-popular baseline.
    :param n_catalog_items: Catalog size (for coverage / gini).
    :param candidate_source: Label recorded in the protocol (``full_catalog``,
        ``available_items`` or the candidate provider's name).
    :param seed: Seed of the random tie-break (and of the bootstrap and score sample,
        each with its own generator, so they never change the ranking).
    :param n_bootstrap: Bootstrap resamples for the confidence intervals; ``0`` skips them.
    :param score_sample_size: Cap on :attr:`RankingResult.other_scores`.
    :param reranker: A :class:`mars_rec.reranking.Reranker`. Each query's top
        ``rerank_depth`` candidates (model order, same tie-break) are re-ranked
        and the served lists are evaluated; the popularity baseline is not
        re-ranked. With :class:`~mars_rec.reranking.IdentityReranker` the
        metrics equal those without a reranker.
    :param rerank_context: The :class:`~mars_rec.reranking.RerankContext`
        (item attributes, seeded generator); defaults to an empty one.
    :param rerank_depth: Candidates handed to the reranker per query (at least the largest cutoff).
    :param rerank_block_size: Queries per block for batch rerankers.
    :param timestamps: Per-query timestamps (aligned with ``queries``): the stream
        order of stateful / batch rerankers.
    :param groups: Item groups: adds :func:`compute_group_exposure_metrics` to the model's and
        the baseline's metrics (candidates per group counted after removing seen items).
    """
    if not (len(queries) == len(scores) == len(candidates)):
        raise ValueError("queries, scores and candidates must be aligned")
    if timestamps is not None and len(timestamps) != len(queries):
        raise ValueError("timestamps must be aligned with queries")
    ks = sorted(set(int(k) for k in ks))
    max_k = ks[-1]
    pool_k = max(max_k, int(rerank_depth)) if reranker is not None else max_k
    rng = np.random.default_rng(seed)
    baseline_rng = np.random.default_rng(seed + 1)

    seen = history.seen if history is not None else {}
    popularity = history.popularity if history is not None else None

    keep: List[int] = []
    relevant: List[np.ndarray] = []
    top_items: List[np.ndarray] = []
    top_scores: List[np.ndarray] = []
    baseline_items: List[np.ndarray] = []
    n_candidates: List[int] = []
    n_relevant_total = 0
    n_relevant_seen = 0
    relevant_scores: List[np.ndarray] = []
    other_scores: List[np.ndarray] = []
    score_rng = np.random.default_rng(seed + 2)
    per_query_cap = max(1, -(-score_sample_size // max(len(queries), 1)))
    member = groups.membership if groups is not None else None
    candidate_counts: List[np.ndarray] = []
    pool_counts: Dict[int, np.ndarray] = {}

    for q in range(len(queries)):
        pool = candidates[q]
        cand = np.asarray(pool, dtype=np.int64)
        score = scores[q]
        score = score.detach().cpu().numpy() if hasattr(score, "detach") else np.asarray(score)
        user_seen = seen.get(int(queries.users[q]))
        rel = queries.relevant[q]
        n_relevant_total += len(rel)
        if user_seen is not None and len(user_seen):
            not_seen = ~np.isin(cand, user_seen)
            cand, score = cand[not_seen], score[not_seen]
            rel_kept = rel[~np.isin(rel, user_seen)]
            n_relevant_seen += len(rel) - len(rel_kept)
            rel = rel_kept
        if len(rel) == 0:
            continue

        # The tie-break draws one number per candidate whatever k is, so the first
        # max_k of a deeper pool are exactly the plain top-max_k.
        items, item_scores = rank_candidates(score, cand, pool_k, rng)
        if member is not None:
            # Pools shared by many queries (the catalogue) are counted once; seen items are subtracted.
            if id(pool) not in pool_counts:
                pool_counts[id(pool)] = group_candidate_counts([np.asarray(pool, dtype=np.int64)], member)[0]
            counts = pool_counts[id(pool)].copy()
            if user_seen is not None and len(user_seen):
                original = np.asarray(pool, dtype=np.int64)
                removed = original[np.isin(original, user_seen)]
                counts -= member[removed[(removed >= 0) & (removed < len(member))]].sum(axis=0)
            candidate_counts.append(counts)
        is_relevant = np.isin(cand, rel)
        relevant_scores.append(np.asarray(score[is_relevant], dtype=np.float64))
        others = np.asarray(score[~is_relevant], dtype=np.float64)
        if len(others) > per_query_cap:  # sampled with replacement: O(cap), not O(candidates)
            others = others[score_rng.integers(0, len(others), size=per_query_cap)]
        other_scores.append(others)
        keep.append(q)
        relevant.append(rel)
        top_items.append(items)
        top_scores.append(item_scores)
        n_candidates.append(len(cand))
        if popularity is not None:
            pop_scores = np.where(cand < len(popularity), popularity[np.minimum(cand, len(popularity) - 1)], 0.0)
            baseline_items.append(rank_candidates(pop_scores, cand, max_k, baseline_rng)[0])

    evaluated = queries.subset(np.asarray(keep, dtype=np.int64))
    rerank_protocol: Optional[Dict[str, Any]] = None
    if reranker is not None:
        top_items, top_scores, rerank_protocol = _apply_reranker(
            reranker,
            evaluated,
            top_items,
            top_scores,
            max_k,
            rerank_context,
            rerank_block_size,
            [timestamps[q] for q in keep] if timestamps is not None else None,
            n_catalog_items,
            seed,
        )
        rerank_protocol["depth"] = int(pool_k)
    metric_kwargs = dict(
        ks=ks,
        users=evaluated.users,
        n_catalog_items=n_catalog_items,
        item_popularity=popularity,
        n_popularity_users=history.n_users if history is not None else 0,
    )
    model_per_user: Dict[str, np.ndarray] = {}
    baseline_per_user: Dict[str, np.ndarray] = {}
    metrics = compute_ranking_metrics(top_items, relevant, per_user=model_per_user, **metric_kwargs)
    baseline = (
        compute_ranking_metrics(baseline_items, relevant, per_user=baseline_per_user, **metric_kwargs)
        if popularity is not None
        else {}
    )
    if groups is not None and keep:
        group_kwargs = dict(groups=groups, ks=ks, candidate_counts=np.vstack(candidate_counts), users=evaluated.users)
        metrics.update(compute_group_exposure_metrics(top_items, relevant, **group_kwargs))
        if baseline:
            baseline.update(compute_group_exposure_metrics(baseline_items, relevant, **group_kwargs))
    per_query_all: Dict[str, np.ndarray] = {}
    compute_ranking_metrics(top_items, relevant, ks=ks, per_user=per_query_all)  # users=None: one value per query
    per_query = {k: v for k, v in per_query_all.items() if k.split("@")[0] in PER_QUERY_METRICS}
    intervals = (
        paired_bootstrap_ci(model_per_user, baseline_per_user or None, n_resamples=n_bootstrap, seed=seed)
        if n_bootstrap > 0
        else {}
    )
    other = np.concatenate(other_scores) if other_scores else np.empty(0)
    if len(other) > score_sample_size:
        other = other[score_rng.integers(0, len(other), size=score_sample_size)]

    n_cand = np.asarray(n_candidates, dtype=np.int64)
    protocol = {
        "candidates": candidate_source,
        "exclude_seen": history is not None,
        "aggregation": "mean over queries per user, then over users",
        "tie_break": f"random (seed={seed})",
        "ks": ks,
        "n_test_rows": int(queries.n_rows),
        "n_positive_rows": int(queries.n_positive_rows),
        "n_queries": int(len(evaluated)),
        "n_queries_dropped": int(len(queries) - len(evaluated)),
        "n_users": int(len(np.unique(evaluated.users))),
        "n_relevant": int(n_relevant_total - n_relevant_seen),
        "n_relevant_seen_dropped": int(n_relevant_seen),
        "avg_candidates": float(n_cand.mean()) if len(n_cand) else 0.0,
        "n_catalog_items": int(n_catalog_items) if n_catalog_items else None,
    }
    if intervals:
        protocol["confidence_intervals"] = (
            f"95% percentile bootstrap over users, model and baseline paired ({n_bootstrap} resamples, seed={seed})"
        )
    if rerank_protocol is not None:
        protocol["reranker"] = rerank_protocol
    return RankingResult(
        metrics=metrics,
        baseline_metrics=baseline,
        protocol=protocol,
        queries=evaluated,
        top_items=top_items,
        top_scores=top_scores,
        n_candidates=n_cand,
        confidence_intervals=intervals,
        relevant_scores=np.concatenate(relevant_scores) if relevant_scores else np.empty(0),
        other_scores=other,
        per_query=per_query,
    )


def _check_rerank_needs(reranker: Any, context: Any) -> None:
    """Fail early when a reranker asks for what the context does not carry."""
    missing = [
        attr
        for flag, attr, value in (
            ("needs_model", "model", context.model),
            ("needs_inputs", "query_inputs", context.query_inputs),
            ("needs_validation_reference", "reference_group_shares", context.reference_group_shares),
        )
        if getattr(reranker, flag, False) and value is None
    ]
    if missing:
        raise ValueError(
            f"{type(reranker).__name__} needs {', '.join(missing)}, which this rerank context does not carry "
            "(only the evaluation of a trained run provides them)"
        )


def _apply_reranker(
    reranker: Any,
    queries: RankingQueries,
    pools: List[np.ndarray],
    pool_scores: List[np.ndarray],
    n: int,
    context: Optional[Any],
    block_size: int,
    timestamps: Optional[List[Optional[float]]],
    n_catalog_items: Optional[int],
    seed: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], Dict[str, Any]]:
    """Re-rank each query's pool (:func:`mars_rec.reranking.rerank_queries`); served lists of ``n`` items."""
    from mars_rec.reranking import RerankContext, RerankQuery, rerank_queries

    if context is None:
        n_items = int(max((int(p.max()) + 1 for p in pools if len(p)), default=0))
        context = RerankContext(n_items=max(n_items, int(n_catalog_items or 0)), rng=np.random.default_rng(seed))
    _check_rerank_needs(reranker, context)
    with_inputs = bool(getattr(reranker, "needs_inputs", False))
    rerank_inputs = [
        RerankQuery(
            candidates=pool,
            scores=pool_scores[i],
            user=queries.users[i],
            timestamp=None if timestamps is None or timestamps[i] is None else float(timestamps[i]),
            index=i,
            inputs=context.query_inputs(i) if with_inputs else None,
        )
        for i, pool in enumerate(pools)
    ]
    served = rerank_queries(reranker, rerank_inputs, n, context, block_size=block_size)
    items = [pool[pos] for pool, pos in zip(pools, served)]
    scores = [score[pos] for score, pos in zip(pool_scores, served)]
    has_time = bool(rerank_inputs) and all(q.timestamp is not None for q in rerank_inputs)
    protocol = dict(reranker.describe())
    protocol["order"] = (
        ("timestamp" if has_time else "query order") if (reranker.stateful or reranker.batch) else "independent"
    )
    if reranker.batch:
        protocol["block_size"] = int(block_size)
    return items, scores, protocol


# ---------------------------------------------------------------------------
# ROC-AUC
# ---------------------------------------------------------------------------


def _to_numpy(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def compute_roc_auc(scores: Any, targets: Any) -> Dict[str, float]:
    """ROC-AUC of the model's raw outputs (array or tensor).

    - **Binary** (``scores`` is ``[N]`` or ``[N, 1]``): ``{"roc_auc": ...}``.
      ROC-AUC depends only on the order of the scores, so they are used as
      returned by the model, whatever the loss: no sigmoid (it saturates to
      exactly 1.0 in float32 for large logits, creating ties) and no clipping
      (it flattens every out-of-range score into a tie).
    - **Multi-class** (``scores`` is ``[N, C]`` logits, ``targets`` class
      indices): ``{"roc_auc_ovr": ...}``, the macro one-vs-rest ROC-AUC over
      the softmax probabilities of the classes present in ``targets``.

    Returns ``{}`` when the metric is undefined (fewer than two classes in
    ``targets``) or cannot be computed (the error is logged).

    :param scores: Model output, ``[N]`` / ``[N, 1]`` or ``[N, C]``.
    :param targets: ``[N]`` integer labels (binary 0/1, or class indices).
    """
    from sklearn.metrics import roc_auc_score

    scores = _to_numpy(scores).astype(np.float64)
    y_true = _to_numpy(targets).astype(np.int64).ravel()
    present_classes = np.unique(y_true)
    if len(present_classes) < 2:
        logger.warning("ROC-AUC skipped: fewer than 2 classes in the targets (undefined)")
        return {}

    try:
        if scores.ndim == 2 and scores.shape[1] > 1:
            shifted = scores - scores.max(axis=1, keepdims=True)
            probs = np.exp(shifted)
            probs /= probs.sum(axis=1, keepdims=True)
            y_onehot = np.zeros(scores.shape, dtype=np.int64)
            y_onehot[np.arange(len(y_true)), y_true] = 1
            return {
                "roc_auc_ovr": float(
                    roc_auc_score(y_onehot[:, present_classes], probs[:, present_classes], average="macro")
                )
            }
        return {"roc_auc": float(roc_auc_score(y_true, scores.ravel()))}
    except Exception as e:  # noqa: BLE001 — a failed metric must not fail the run
        logger.exception("ROC-AUC computation failed: %s", e)
        return {}
