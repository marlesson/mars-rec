"""Epoch selection under constraints: "the best ``monitor_metric`` among epochs where ``val_x <= c``".

A constraint is one or more comma-separated clauses ``<metric><op><value>``
(``op`` one of ``<=``, ``>=``, ``<``, ``>``), e.g.
``"val_exposure_tv@10<=0.1,val_coverage@10>=0.4"``.

:func:`constrained_score` turns an epoch's metrics into one lower-is-better
number: the monitored metric (negated for ``mode="max"``) when every clause
holds, else :data:`INFEASIBLE_OFFSET` plus the total relative violation. So a
feasible epoch always beats an infeasible one, feasible epochs are ranked by
the monitored metric, and when no epoch is feasible the one closest to
feasibility wins. The training checkpoints / early-stops on this score
(:class:`mars_rec.torch.callbacks.ConstrainedSelectionCallback`) and
:func:`select_epoch` applies the same rule to ``history.csv``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple

#: Added to the violation of an infeasible epoch: larger than any monitored value.
INFEASIBLE_OFFSET = 1e9

#: Key under which the training logs the constrained score (the checkpoint's monitor).
CONSTRAINED_SCORE_KEY = "val_constrained_score"

_CLAUSE = re.compile(r"^\s*([A-Za-z_][\w@.\-]*)\s*(<=|>=|<|>)\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$")


@dataclass(frozen=True)
class Constraint:
    """One clause ``metric op bound``."""

    metric: str
    op: str
    bound: float

    def violation(self, value: float) -> float:
        """How far ``value`` is from satisfying the clause, relative to ``|bound|`` (0 when satisfied).

        Strict inequalities count equality as a violation of zero size plus a
        tiny epsilon, so ``<`` and ``>`` are honoured.
        """
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return math.inf
        scale = max(abs(self.bound), 1e-12)
        if self.op in ("<=", "<"):
            gap = value - self.bound
        else:
            gap = self.bound - value
        if gap > 0 or (gap == 0 and self.op in ("<", ">")):
            return max(gap, 0.0) / scale + (1e-12 if gap == 0 else 0.0)
        return 0.0

    def __str__(self) -> str:
        return f"{self.metric}{self.op}{self.bound:g}"


def parse_constraints(text: Optional[str]) -> List[Constraint]:
    """``"a<=0.1, b>=2"`` → constraints; empty text → ``[]``.

    :raises ValueError: naming the clause that does not parse.
    """
    clauses = [c for c in (text or "").split(",") if c.strip()]
    out = []
    for clause in clauses:
        match = _CLAUSE.match(clause)
        if not match:
            raise ValueError(
                f"constraint clause {clause.strip()!r} is not <metric><op><value> with op in <=, >=, <, > "
                "(e.g. 'val_exposure_tv@10<=0.1')"
            )
        out.append(Constraint(match.group(1), match.group(2), float(match.group(3))))
    return out


def _value(metrics: Mapping[str, Any], name: str) -> Optional[float]:
    value = metrics.get(name)
    if value is None:
        return None
    value = float(value.item() if hasattr(value, "item") else value)
    return value


def violation(metrics: Mapping[str, Any], constraints: Sequence[Constraint]) -> float:
    """Total relative violation of ``constraints`` by ``metrics`` (0 = feasible)."""
    return float(sum(c.violation(_value(metrics, c.metric)) for c in constraints))


def constrained_score(
    metrics: Mapping[str, Any], monitor: str, mode: str, constraints: Sequence[Constraint]
) -> Tuple[float, bool]:
    """``(score, feasible)``: lower-is-better score of one epoch (see the module docstring)."""
    if mode not in ("min", "max"):
        raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
    value = _value(metrics, monitor)
    oriented = math.inf if value is None or math.isnan(value) else (value if mode == "min" else -value)
    excess = violation(metrics, constraints)
    if excess == 0.0:
        return oriented, True
    return INFEASIBLE_OFFSET + min(excess, INFEASIBLE_OFFSET), False


def select_epoch(
    history: Any, monitor: str, mode: str, constraints: Sequence[Constraint]
) -> Tuple[Optional[int], bool]:
    """Row index of the kept epoch in a ``history.csv`` DataFrame and whether it satisfies the constraints.

    Same rule as the training's checkpoint: the lowest :func:`constrained_score`,
    the first epoch on ties. ``(None, False)`` when no row has the monitored metric.
    """
    best, best_score, best_feasible = None, math.inf, False
    for index, row in history.iterrows():
        metrics = {k: v for k, v in row.items() if not (isinstance(v, float) and math.isnan(v))}
        if monitor not in metrics:
            continue
        score, feasible = constrained_score(metrics, monitor, mode, constraints)
        if best is None or score < best_score:
            best, best_score, best_feasible = int(index), score, feasible
    return best, best_feasible


__all__ = [
    "CONSTRAINED_SCORE_KEY",
    "Constraint",
    "INFEASIBLE_OFFSET",
    "constrained_score",
    "parse_constraints",
    "select_epoch",
    "violation",
]
