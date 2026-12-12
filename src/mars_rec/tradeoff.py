"""Trade-off reporting across runs: Pareto fronts and budget selection (``mars-rec results``).

Comparing methods under a fairness / diversity constraint means comparing
**trade-offs**: "the best NDCG@10 at exposure TV <= 0.1", or "the runs no other
run beats on both NDCG@10 and TV". The choice must be made on the **validation**
split and the chosen run reported on **test**; choosing on test overfits it.

Runs are rows of a DataFrame with one column per split and metric,
``"val:<metric>"`` and ``"test:<metric>"`` (see :func:`split_metrics`), plus a
``group`` column (one selection per group, e.g. per method) and ``task_id``.

- :func:`pareto_front`: the non-dominated runs on the selection split.
- :func:`budget_selection`: per group and budget bound, the run with the best
  objective among those satisfying the bound on the selection split, with its
  test values. A budget no run meets is reported as infeasible, not relaxed.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from mars_rec.selection import Constraint

#: Splits a run's metrics are read for.
SPLITS = ("val", "test")

_BUDGET = re.compile(r"^\s*([A-Za-z_][\w@.\-]*)\s*(<=|>=|<|>)\s*(.+?)\s*$")


def column(split: str, metric: str) -> str:
    """``("val", "ndcg@10")`` → ``"val:ndcg@10"``."""
    return f"{split}:{metric}"


def parse_objective(text: str) -> Tuple[str, str]:
    """``"ndcg@10:max"`` → ``("ndcg@10", "max")``; the mode defaults to ``max``.

    :raises ValueError: for an empty metric or a mode other than ``min`` / ``max``.
    """
    metric, _, mode = str(text).partition(":")
    metric, mode = metric.strip(), mode.strip() or "max"
    if not metric or mode not in ("min", "max"):
        raise ValueError(f"objective {text!r} must be '<metric>[:min|max]', e.g. 'ndcg@10:max'")
    return metric, mode


def parse_objectives(text: str) -> List[Tuple[str, str]]:
    """``"ndcg@10:max,exposure_tv@10:min"`` → two objectives (at least two, distinct metrics)."""
    objectives = [parse_objective(part) for part in str(text).split(",") if part.strip()]
    metrics = [m for m, _ in objectives]
    if len(objectives) < 2 or len(set(metrics)) != len(metrics):
        raise ValueError(f"a Pareto front needs two or more distinct objectives, got {text!r}")
    return objectives


@dataclass(frozen=True)
class Budget:
    """A constraint metric with several bounds: ``exposure_tv@10<=0.2,0.1,0.05``."""

    metric: str
    op: str
    bounds: Tuple[float, ...]

    def constraint(self, bound: float) -> Constraint:
        return Constraint(self.metric, self.op, float(bound))

    def label(self, bound: float) -> str:
        return f"{self.op}{bound:g}"


def parse_budget(text: str) -> Budget:
    """``"exposure_tv@10<=0.2,0.1,0.05"`` → :class:`Budget`.

    :raises ValueError: when the text is not ``<metric><op><v1>[,<v2>...]``.
    """
    match = _BUDGET.match(str(text))
    try:
        bounds = tuple(float(v) for v in match.group(3).split(",") if v.strip()) if match else ()
    except ValueError:
        bounds = ()
    if not match or not bounds:
        raise ValueError(
            f"budget {text!r} must be '<metric><op><v1>[,<v2>...]' with op in <=, >=, <, > "
            "(e.g. 'exposure_tv@10<=0.2,0.1,0.05')"
        )
    return Budget(match.group(1), match.group(2), bounds)


def parse_family_map(text: Optional[str]) -> List[Tuple["re.Pattern[str]", str]]:
    """``"fairco_mix.*=FairCo (mix),mmr.*=MMR"`` → ``[(pattern, label), ...]`` in the given order.

    Each pattern must match a whole group name (:func:`re.fullmatch`). The label
    is after the **last** ``=``, so patterns may hold ``=``; they cannot hold ``,``.

    :raises ValueError: an entry without ``=``, an empty label or an invalid regex.
    """
    mapping = []
    for entry in (text or "").split(","):
        if not entry.strip():
            continue
        pattern, sep, label = entry.rpartition("=")
        if not sep or not pattern.strip() or not label.strip():
            raise ValueError(f"family map entry {entry!r} must be '<regex>=<label>'")
        try:
            mapping.append((re.compile(pattern.strip()), label.strip()))
        except re.error as exc:
            raise ValueError(f"family map entry {entry!r}: {exc}") from exc
    return mapping


def map_groups(groups: pd.Series, mapping: Sequence[Tuple["re.Pattern[str]", str]]) -> Tuple[pd.Series, List[str]]:
    """Rename every group the first matching pattern of ``mapping`` covers; also the patterns that matched none."""
    used = set()

    def rename(group: Any) -> Any:
        for i, (pattern, label) in enumerate(mapping):
            if pattern.fullmatch(str(group)):
                used.add(i)
                return label
        return group

    renamed = groups.map(rename)
    return renamed, [pattern.pattern for i, (pattern, _) in enumerate(mapping) if i not in used]


def split_metrics(
    best_metrics: Mapping[str, Any], val_eval: Optional[Mapping[str, Any]], metrics: Sequence[str]
) -> Dict[str, float]:
    """``{"val:<m>": ..., "test:<m>": ...}`` of one run for ``metrics``.

    Test values are the run's test ranking metrics (``<m>`` in ``best_metrics``,
    read from ``metadata.json``). Validation values are the per-epoch
    ``val_<m>`` of the kept epoch (logged when the training ranked the
    validation split every epoch), else ``ranking_metrics`` of an ``eval/val``
    evaluation (``val_eval``). Missing values are NaN.
    """
    out: Dict[str, float] = {}
    for metric in metrics:
        test = best_metrics.get(metric)
        val = best_metrics.get(f"val_{metric}")
        if val is None and val_eval:
            val = val_eval.get(metric)
        out[column("test", metric)] = _number(test)
        out[column("val", metric)] = _number(val)
    return out


def _number(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value


def grid_rows(
    summary: pd.DataFrame,
    metrics: Sequence[str],
    run_task_id: str,
    run_group: str,
    run_config: str,
    grid_name: str,
    include_identity: bool = False,
    group_by_family: bool = False,
) -> List[Dict[str, Any]]:
    """Candidate rows of a reranker grid (``eval/<grid>/rerank/summary.csv``) of one run.

    One row per configuration, with ``val:<m>`` / ``test:<m>`` from the grid's
    per-split rows, ``task_id`` ``<run>/<grid>/<config>``, ``group``
    ``<run group>/<grid family>`` (each post-processing family is selected on its
    own) and ``_config`` = the run's configuration key plus the grid and
    configuration names (so ``aggregate_seeds`` merges the same configuration
    of runs that differ only in ``seed``). The ``identity`` configuration is the
    run itself and is left out unless ``include_identity``; then it belongs to
    the run's own group (``run_group``, also with ``group_by_family``) with
    ``source`` ``"identity"``, so it can stand in for the run row. With
    ``group_by_family`` the group is the family alone, so the same family on
    several base runs is one group (a method leaderboard). ``base`` and
    ``config`` name the base run and ``<grid>/<config>``.
    """
    rows: List[Dict[str, Any]] = []
    for (config, family), part in summary.groupby(["config", "family"], sort=False):
        identity = config == "identity"
        if identity and not include_identity:
            continue
        if identity:
            group = run_group
        else:
            group = str(family) if group_by_family else f"{run_group}/{family}"
        row: Dict[str, Any] = {
            "task_id": f"{run_task_id}/{grid_name}/{config}",
            "group": group,
            "_config": f"{run_config}|{grid_name}|{config}",
            "source": "identity" if identity else "grid",
            "base": run_task_id,
            "config": f"{grid_name}/{config}",
        }
        for split in SPLITS:
            values = part[part["split"] == split]
            for metric in metrics:
                value = values[metric].iloc[0] if len(values) and metric in values else math.nan
                row[column(split, metric)] = _number(value)
        rows.append(row)
    return rows


def _oriented(frame: pd.DataFrame, split: str, objectives: Sequence[Tuple[str, str]]) -> np.ndarray:
    """Objective values as a lower-is-better matrix."""
    cols = [frame[column(split, m)].to_numpy(dtype=float) * (1.0 if mode == "min" else -1.0) for m, mode in objectives]
    return np.column_stack(cols) if cols else np.empty((len(frame), 0))


def pareto_mask(values: np.ndarray) -> np.ndarray:
    """Non-dominated rows of a lower-is-better ``[n, d]`` matrix.

    A row is dominated when another row is no worse on every column and
    strictly better on one. Identical rows do not dominate each other.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        no_worse = (values <= values[i]).all(axis=1)
        better = (values < values[i]).any(axis=1)
        keep[i] = not (no_worse & better).any()
    return keep


def pareto_front(frame: pd.DataFrame, objectives: Sequence[Tuple[str, str]], select_on: str = "val") -> pd.DataFrame:
    """Runs of ``frame`` on the Pareto front of ``objectives`` on the ``select_on`` split.

    Runs missing any objective on that split are left out. The front is sorted by
    the first objective, best first; the other split's values are kept for reporting.
    """
    _check_split(select_on)
    needed = [column(select_on, m) for m, _ in objectives]
    _check_columns(frame, needed)
    complete = frame.dropna(subset=needed)
    if complete.empty:
        return complete
    front = complete[pareto_mask(_oriented(complete, select_on, objectives))]
    first, mode = objectives[0]
    return front.sort_values(column(select_on, first), ascending=mode == "min", kind="stable")


def budget_selection(
    frame: pd.DataFrame,
    objective: Tuple[str, str],
    budget: Budget,
    select_on: str = "val",
    group_column: str = "group",
) -> pd.DataFrame:
    """Per group and budget bound, the run with the best objective that meets the bound on ``select_on``.

    Returns one row per ``(group, bound)`` with ``task_id`` (``None`` when no run
    of the group meets the bound: infeasible budgets are not relaxed),
    ``feasible``, and the objective and constraint values on every split
    (``val:<m>``, ``test:<m>``, and ``<column>_std`` after :func:`aggregate_seeds`). The test constraint can be violated by a run
    chosen on validation: it is reported as is.
    """
    _check_split(select_on)
    metric, mode = objective
    sel_obj, sel_con = column(select_on, metric), column(select_on, budget.metric)
    _check_columns(frame, [sel_obj, sel_con])
    value_cols = list(dict.fromkeys(column(s, m) for s in SPLITS for m in (metric, budget.metric)))
    value_cols += [f"{c}_std" for c in value_cols if f"{c}_std" in frame.columns]  # from aggregate_seeds
    info_cols = [c for c in ("base", "config") if c in frame.columns]
    rows = []
    for group, runs in frame.groupby(group_column, sort=True, dropna=False):
        runs = runs.dropna(subset=[sel_obj, sel_con])
        for bound in budget.bounds:
            constraint = budget.constraint(bound)
            ok = runs[[constraint.violation(v) == 0.0 for v in runs[sel_con]]]
            row: Dict[str, Any] = {group_column: group, "budget": budget.label(bound), "bound": bound}
            if ok.empty:
                rows.append(
                    {
                        **row,
                        "task_id": None,
                        "feasible": False,
                        **{c: None for c in info_cols},
                        **{c: math.nan for c in value_cols},
                    }
                )
                continue
            best = ok[sel_obj].idxmax() if mode == "max" else ok[sel_obj].idxmin()
            chosen = ok.loc[best]
            rows.append(
                {
                    **row,
                    "task_id": chosen["task_id"],
                    "feasible": True,
                    **{c: chosen[c] for c in info_cols},
                    **{c: chosen[c] if c in chosen else math.nan for c in value_cols},
                }
            )
    return pd.DataFrame(rows)


def aggregate_seeds(frame: pd.DataFrame, key_column: str = "_config") -> pd.DataFrame:
    """One row per configuration (runs sharing ``key_column``): split metrics averaged over seeds.

    Adds ``n_seeds`` and, for every metric column, ``<column>_std`` (NaN for one seed).
    ``task_id`` is the first run's id with ``(+n)`` for the others.
    """
    metric_cols = [c for c in frame.columns if c.split(":", 1)[0] in SPLITS and ":" in c]
    rows = []
    for _, runs in frame.groupby(key_column, sort=False):
        row = runs.iloc[0].to_dict()
        row["n_seeds"] = len(runs)
        row["task_id"] = str(runs["task_id"].iloc[0]) + (f" (+{len(runs) - 1})" if len(runs) > 1 else "")
        for col in metric_cols:
            values = runs[col].astype(float)
            row[col] = values.mean()
            row[f"{col}_std"] = values.std(ddof=1) if values.notna().sum() > 1 else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"select_on must be one of {SPLITS}, got {split!r}")


def _check_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [c for c in columns if c not in frame.columns or frame[c].isna().all()]
    if missing:
        raise ValueError(
            f"no run has {', '.join(missing)}. Validation ranking metrics come from training with a "
            "val_<metric> monitor (or monitor_constraint), test ones from ranking_metrics=True."
        )


__all__ = [
    "SPLITS",
    "Budget",
    "aggregate_seeds",
    "budget_selection",
    "column",
    "grid_rows",
    "pareto_front",
    "pareto_mask",
    "parse_budget",
    "parse_objective",
    "parse_objectives",
    "split_metrics",
]


# ---------------------------------------------------------------------------
# Matched comparison: a baseline grid configuration at the target's level (compare --target / --against)
# ---------------------------------------------------------------------------

_MATCH = re.compile(r"^\s*([A-Za-z_][\w@.\-]*)\s*(<=|>=|<|>)\s*(target|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$")


@dataclass(frozen=True)
class MatchClause:
    """``metric op target`` (the target's own value) or ``metric op <number>``."""

    metric: str
    op: str
    rhs: Optional[float]  # None: the target's value

    def constraint(self, target_values: Mapping[str, float]) -> Constraint:
        bound = target_values.get(self.metric, math.nan) if self.rhs is None else self.rhs
        return Constraint(self.metric, self.op, float(bound))

    def __str__(self) -> str:
        return f"{self.metric}{self.op}{'target' if self.rhs is None else f'{self.rhs:g}'}"


def parse_match(text: str) -> List[MatchClause]:
    """``"exposure_tv@1<=target,coverage@10>=0.2"`` → clauses.

    :raises ValueError: an empty text or a clause that is not ``<metric><op><target|number>``.
    """
    clauses = []
    for part in str(text or "").split(","):
        if not part.strip():
            continue
        match = _MATCH.match(part)
        if not match:
            raise ValueError(
                f"match clause {part.strip()!r} must be '<metric><op>target' or '<metric><op><number>' "
                "with op in <=, >=, <, > (e.g. 'exposure_tv@1<=target')"
            )
        rhs = None if match.group(3) == "target" else float(match.group(3))
        clauses.append(MatchClause(match.group(1), match.group(2), rhs))
    if not clauses:
        raise ValueError("--match needs at least one clause, e.g. 'exposure_tv@1<=target'")
    return clauses


def matched_selection(
    summary: pd.DataFrame,
    target_values: Mapping[str, float],
    clauses: Sequence[MatchClause],
    objective: Tuple[str, str],
    family: Optional[str] = None,
    select_on: str = "val",
) -> List[Dict[str, Any]]:
    """Per family of a reranker grid, the best ``objective`` among the configurations that meet ``clauses``.

    The clauses are checked on the ``select_on`` rows of ``summary`` (a grid's
    ``summary.csv``) against ``target_values`` (the target's values on that
    split). Ties keep the configuration listed first in the grid. ``identity``
    is left out; ``family`` restricts the choice to one family. Every family gets
    a record, with ``config`` ``None`` when no configuration is feasible.

    :raises ValueError: an unknown family, or a metric the grid does not have.
    """
    _check_split(select_on)
    metric, mode = objective
    needed = [metric] + [c.metric for c in clauses]
    missing = [m for m in dict.fromkeys(needed) if m not in summary.columns]
    if missing:
        raise ValueError(f"the grid has no {missing} (available: {[c for c in summary.columns if '@' in c]})")
    rows = summary[summary["config"] != "identity"]
    families = list(dict.fromkeys(rows["family"]))
    if family is not None:
        if family not in families:
            raise ValueError(f"the grid has no family {family!r} (families: {families})")
        families = [family]
    constraints = [c.constraint(target_values) for c in clauses]
    out = []
    for fam in families:
        part = rows[(rows["family"] == fam) & (rows["split"] == select_on)]
        ok = part[[all(c.violation(_number(r[c.metric])) == 0.0 for c in constraints) for _, r in part.iterrows()]]
        record: Dict[str, Any] = {"family": fam, "n_candidates": len(part), "n_feasible": len(ok), "config": None}
        if len(ok):
            values = ok[metric].astype(float)
            record["config"] = ok.loc[values.idxmax() if mode == "max" else values.idxmin(), "config"]
        out.append(record)
    return out


def grid_value(summary: pd.DataFrame, config: str, split: str, metric: str) -> float:
    """``metric`` of one configuration on one split of a grid's ``summary.csv`` (NaN when absent)."""
    rows = summary[(summary["config"] == config) & (summary["split"] == split)]
    return _number(rows[metric].iloc[0]) if len(rows) and metric in rows else math.nan
