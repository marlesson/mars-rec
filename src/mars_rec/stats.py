"""Paired significance tests between two models evaluated on the same queries.

Offline recommender comparisons are decided per user: both models are ranked on
the same test queries, each user gets one value per model (the mean over that
user's queries, as in :func:`mars_rec.evaluation.compute_ranking_metrics`), and
the test looks at the per-user differences ``d = b - a``. Pairing removes the
variance between users, so it detects much smaller differences than comparing
two means (or two sets of seeds).

- :func:`paired_bootstrap` — percentile confidence interval of ``mean(d)`` by
  resampling users with replacement, and the two-sided p-value of the bootstrap
  distribution shifted to the null (``mean(d) = 0``).
- :func:`paired_permutation` — randomisation (sign-flip) test: under the null the
  two models are exchangeable for each user, so the sign of each ``d_u`` is
  random. Exact over the ``2^n`` flips when ``n`` is small, Monte Carlo otherwise.
- :func:`holm` — Holm-Bonferroni adjustment of several p-values.

Each function uses its own ``numpy.random.Generator`` seeded by ``seed``, so
results are reproducible and the global random state is untouched. Only numpy is
needed. ``mars-rec compare`` applies them to the
``per_query.parquet`` files written by the test evaluation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Above this many users the sign-flip test is Monte Carlo instead of exact.
EXACT_PERMUTATION_MAX_USERS = 16


@dataclass
class PairedTestResult:
    """Outcome of a paired comparison of ``b`` against ``a`` (difference = ``b - a``).

    :ivar n: Paired units (users).
    :ivar mean_a: Mean of ``a``.
    :ivar mean_b: Mean of ``b``.
    :ivar difference: ``mean_b - mean_a``.
    :ivar relative_difference: ``difference / mean_a`` (``nan`` when ``mean_a`` is 0).
    :ivar ci_low: Lower bound of the bootstrap confidence interval of ``difference``.
    :ivar ci_high: Upper bound.
    :ivar p_value: Two-sided p-value of the test.
    :ivar test: ``"bootstrap"`` or ``"permutation"``.
    :ivar n_resamples: Resamples behind the p-value (``2^n`` for an exact permutation test).
    :ivar level: Confidence level of the interval.
    """

    n: int
    mean_a: float
    mean_b: float
    difference: float
    relative_difference: float
    ci_low: float
    ci_high: float
    p_value: float
    test: str
    n_resamples: int
    level: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def _paired(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"a and b must be 1-D arrays of the same length, got {a.shape} and {b.shape}")
    if len(a) < 2:
        raise ValueError(f"a paired test needs at least 2 units, got {len(a)}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("a and b must not contain nan or inf")
    return b - a


def _bootstrap_means(d: np.ndarray, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Means of ``n_resamples`` resamples of ``d`` (users drawn with replacement), in chunks."""
    n = len(d)
    out = np.empty(n_resamples)
    chunk = max(1, min(n_resamples, 4_000_000 // n))
    for start in range(0, n_resamples, chunk):
        size = min(chunk, n_resamples - start)
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=size)  # [size, n]
        out[start : start + size] = counts @ d / n
    return out


def _result(a, b, d, ci, p_value, test, n_resamples, level) -> PairedTestResult:
    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    diff = float(d.mean())
    return PairedTestResult(
        n=len(d),
        mean_a=mean_a,
        mean_b=mean_b,
        difference=diff,
        relative_difference=diff / mean_a if mean_a != 0 else float("nan"),
        ci_low=float(ci[0]),
        ci_high=float(ci[1]),
        p_value=float(min(1.0, p_value)),
        test=test,
        n_resamples=int(n_resamples),
        level=float(level),
    )


def bootstrap_ci(d: np.ndarray, n_resamples: int = 10_000, level: float = 0.95, seed: int = 0) -> List[float]:
    """Percentile bootstrap interval of ``mean(d)`` (resampling the units of ``d``)."""
    d = np.asarray(d, dtype=np.float64)
    means = _bootstrap_means(d, n_resamples, np.random.default_rng(seed))
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(means, [tail, 100.0 - tail])
    return [float(lo), float(hi)]


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 10_000, level: float = 0.95, seed: int = 0
) -> PairedTestResult:
    """Paired bootstrap of ``mean(b - a)``: percentile interval and two-sided p-value.

    The p-value is the share of resampled means at least as far from the
    observed mean as the observed mean is from 0, i.e. the bootstrap
    distribution shifted to the null: ``(1 + #{|m* - d̄| >= |d̄|}) / (1 + B)``.
    Identical inputs give a difference of 0 and ``p = 1``.

    :param a: Per-user values of the reference model.
    :param b: Per-user values of the other model, same users in the same order.
    :param n_resamples: Bootstrap resamples ``B``.
    :param level: Confidence level of the interval.
    :param seed: Seed of the resampling.
    """
    d = _paired(a, b)
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    means = _bootstrap_means(d, n_resamples, np.random.default_rng(seed))
    tail = (1.0 - level) / 2.0 * 100.0
    ci = np.percentile(means, [tail, 100.0 - tail])
    observed = d.mean()
    extreme = np.abs(means - observed) >= abs(observed) - 1e-12
    p_value = (1 + extreme.sum()) / (1 + n_resamples)
    return _result(a, b, d, ci, p_value, "bootstrap", n_resamples, level)


def paired_permutation(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 10_000, level: float = 0.95, seed: int = 0
) -> PairedTestResult:
    """Paired randomisation (sign-flip) test of ``mean(b - a) = 0``.

    Under the null each user's difference is as likely to be ``+d_u`` as
    ``-d_u``. The p-value is the share of sign assignments whose mean is at
    least as extreme as the observed one: exact (all ``2^n``) with at most
    :data:`EXACT_PERMUTATION_MAX_USERS` users, else ``(1 + hits) / (1 + B)``
    over ``B`` random assignments. The interval is the bootstrap one of
    :func:`paired_bootstrap` (same seed).
    """
    d = _paired(a, b)
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    n = len(d)
    rng = np.random.default_rng(seed)
    observed = abs(d.mean())
    if n <= EXACT_PERMUTATION_MAX_USERS:
        signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)  # every assignment
        means = signs @ d / n
        p_value = float(np.mean(np.abs(means) >= observed - 1e-12))
        resamples = 2**n
    else:
        hits = 0
        chunk = max(1, min(n_resamples, 4_000_000 // n))
        for start in range(0, n_resamples, chunk):
            size = min(chunk, n_resamples - start)
            signs = rng.choice(np.array([-1.0, 1.0]), size=(size, n))
            hits += int((np.abs(signs @ d / n) >= observed - 1e-12).sum())
        p_value = (1 + hits) / (1 + n_resamples)
        resamples = n_resamples
    ci = bootstrap_ci(d, n_resamples=n_resamples, level=level, seed=seed)
    return _result(a, b, d, ci, p_value, "permutation", resamples, level)


PAIRED_TESTS = {"bootstrap": paired_bootstrap, "permutation": paired_permutation}


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as the input).

    Controls the family-wise error rate over all the comparisons: the i-th
    smallest p-value is multiplied by ``m - i`` (``i`` from 0) and the result
    made monotone and capped at 1.
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, np.maximum.accumulate(p[order] * (m - np.arange(m))))
    out = np.empty(m)
    out[order] = adjusted
    return out


def per_user_means(values: Sequence[float], users: Sequence) -> Tuple[np.ndarray, np.ndarray]:
    """Mean of ``values`` per user: ``(users in sorted order, their means)``.

    This is the aggregation of :func:`mars_rec.evaluation.compute_ranking_metrics`
    (queries averaged per user first), so the mean of the result is the metric.
    """
    keys, inverse = np.unique(np.asarray(users), return_inverse=True)
    values = np.asarray(values, dtype=np.float64)
    sums = np.bincount(inverse, weights=values, minlength=len(keys))
    counts = np.bincount(inverse, minlength=len(keys))
    return keys, sums / counts
