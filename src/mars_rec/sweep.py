"""Sequential parameter sweeps: a grid or one-at-a-time variations of a base run file (``mars-rec sweep``).

A sweep is a base run file (:mod:`mars_rec.run_config`) plus a grid file that
maps parameters to lists of values::

    # sweep.toml
    learning_rate = [0.01, 0.003]
    "recommender_extra_params.n_factors" = [8, 32]

    # or, equivalently, as a nested table
    [recommender_extra_params]
    n_factors = [8, 32]

- ``mode="grid"``: the Cartesian product of every list.
- ``mode="one-at-a-time"``: the base configuration, then each parameter varied
  alone over its values, the others kept at their base value (the usual first
  pass when tuning one model).

Every configuration is trained once per seed through the same code path as
``mars-rec run supervised --config`` (same task ids, so finished runs are
reused). The configurations are then ranked by a **validation** metric of the
kept epoch, optionally under constraints (:mod:`mars_rec.selection`), and the
sweep is recorded under ``OUTPUT_PATH/sweeps/<sweep_id>/``:

- ``sweep.json``: the base configuration, grid, mode, seeds, selection rule and
  every run (label, overrides, seed, task id, status);
- ``sweep.csv``: one row per configuration, best first.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from mars_rec.selection import constrained_score, parse_constraints

SWEEP_MODES = ("grid", "one-at-a-time")

#: ``sweep.json`` / ``sweep.csv`` file names inside a sweep directory.
SWEEP_JSON = "sweep.json"
SWEEP_CSV = "sweep.csv"


@dataclass
class SweepRun:
    """One training run of a sweep: a configuration (``label``, ``overrides``) and a seed."""

    label: str
    overrides: Dict[str, Any]
    config: Dict[str, Any]
    seed: Optional[int] = None
    task_id: Optional[str] = None
    task_dir: Optional[str] = None
    status: str = "pending"
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "overrides": self.overrides,
            "seed": self.seed,
            "task_id": self.task_id,
            "status": self.status,
        }


def flatten_grid(grid: Mapping[str, Any], prefix: str = "") -> Dict[str, List[Any]]:
    """``{"a": [1, 2], "extra": {"k": [3]}}`` → ``{"a": [1, 2], "extra.k": [3]}``.

    Nested mappings become dotted keys. A scalar is a single value. A list
    must not be empty.

    :raises ValueError: for an empty list of values.
    """
    out: Dict[str, List[Any]] = {}
    for key, value in grid.items():
        name = f"{prefix}{str(key).replace('-', '_')}"
        if isinstance(value, Mapping):
            out.update(flatten_grid(value, prefix=f"{name}."))
            continue
        values = list(value) if isinstance(value, (list, tuple)) else [value]
        if not values:
            raise ValueError(f"sweep parameter {name!r} has an empty list of values")
        out[name] = values
    return out


def get_dotted(config: Mapping[str, Any], key: str, default: Any = None) -> Any:
    """``config["a"]["b"]`` for ``key="a.b"``; ``default`` when a level is missing."""
    node: Any = config
    for part in key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def set_dotted(config: Dict[str, Any], key: str, value: Any) -> Dict[str, Any]:
    """A deep copy of ``config`` with ``key`` (dotted) set to ``value``."""
    out = copy.deepcopy(config)
    node = out
    parts = key.split(".")
    for part in parts[:-1]:
        child = node.get(part)
        node[part] = dict(child) if isinstance(child, Mapping) else {}
        node = node[part]
    node[parts[-1]] = value
    return out


def _format(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return str(value)


def _short_names(keys: Sequence[str]) -> Dict[str, str]:
    """Last part of each dotted key, or the whole key when two keys share their last part."""
    last = [key.split(".")[-1] for key in keys]
    return {key: short if last.count(short) == 1 else key for key, short in zip(keys, last)}


def _label(overrides: Mapping[str, Any], names: Mapping[str, str]) -> str:
    if not overrides:
        return "base"
    return ",".join(f"{names[key]}={_format(value)}" for key, value in overrides.items())


def expand_sweep(
    base: Mapping[str, Any],
    grid: Mapping[str, Any],
    mode: str = "grid",
    defaults: Optional[Mapping[str, Any]] = None,
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """The sweep's configurations as ``(label, overrides, config)``, in run order.

    ``grid`` is flattened with :func:`flatten_grid`. In ``one-at-a-time`` mode
    the first configuration is the base (label ``base``) and a value equal to the
    parameter's base value (from ``base``, else ``defaults``) is not repeated.
    Labels are ``<param>=<value>,...`` with the last part of dotted names (the
    whole name when two parameters share it).

    :raises ValueError: unknown mode, empty grid or duplicate labels.
    """
    if mode not in SWEEP_MODES:
        raise ValueError(f"mode must be one of {SWEEP_MODES}, got {mode!r}")
    flat = flatten_grid(grid)
    if not flat:
        raise ValueError("the sweep grid is empty: map parameters to lists of values")
    base = dict(base)
    defaults = defaults or {}
    overrides_list: List[Dict[str, Any]] = []
    if mode == "grid":
        keys = list(flat)
        overrides_list = [dict(zip(keys, values)) for values in itertools.product(*(flat[k] for k in keys))]
    else:
        overrides_list.append({})
        for key, values in flat.items():
            base_value = get_dotted(base, key, get_dotted(defaults, key))
            overrides_list.extend({key: v} for v in values if v != base_value)
    names = _short_names(list(flat))
    out = []
    for overrides in overrides_list:
        config = base
        for key, value in overrides.items():
            config = set_dotted(config, key, value)
        out.append((_label(overrides, names), overrides, config))
    labels = [label for label, _, _ in out]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(f"the sweep has duplicate configurations {duplicates}: a value is listed twice")
    return out


def sweep_id(task_family: str, base: Mapping[str, Any], grid: Mapping[str, Any], mode: str, seeds: Sequence) -> str:
    """Deterministic id of a sweep: re-running the same sweep reuses its directory."""
    payload = json.dumps(
        {"task": task_family, "base": base, "grid": flatten_grid(grid), "mode": mode, "seeds": list(seeds)},
        sort_keys=True,
        default=str,
    )
    return "sweep-" + hashlib.sha1(payload.encode()).hexdigest()[:12]


def config_hash(config: Mapping[str, Any]) -> str:
    """Short hash of a (base) configuration, recorded in ``sweep.json``."""
    return hashlib.sha1(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:12]


def parse_objective(text: str) -> Tuple[str, str]:
    """``"val_ndcg@10:max"`` → ``("val_ndcg@10", "max")``; the mode defaults to ``min`` for ``*loss*``, else ``max``."""
    metric, _, mode = str(text).partition(":")
    metric = metric.strip()
    mode = mode.strip() or ("min" if "loss" in metric else "max")
    if not metric or mode not in ("min", "max"):
        raise ValueError(f"selection {text!r} must be '<metric>[:min|max]', e.g. 'val_ndcg@10:max'")
    return metric, mode


def rank_configurations(
    runs: Sequence[SweepRun],
    metrics: Mapping[str, Mapping[str, Any]],
    select: str,
    constraint: str = "",
    report: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """One row per configuration, best first.

    ``metrics`` maps a task id to the run's metrics at the kept epoch (and its
    test metrics), as ``mars-rec results`` reads them. Seeds of a configuration
    are averaged; a configuration is ranked by
    :func:`mars_rec.selection.constrained_score` of those means (feasible first,
    then by the selection metric; when none is feasible, the closest first).
    Runs without metrics (failed, skipped) leave the configuration's values NaN,
    and configurations without the selection metric come last.

    Each row has ``rank``, ``label``, the overrides, ``n_seeds``, the selection
    and constraint metrics, ``feasible``, the ``report`` metrics and ``task_ids``.
    """
    metric, mode = parse_objective(select)
    constraints = parse_constraints(constraint)
    names = list(dict.fromkeys([metric] + [c.metric for c in constraints] + list(report)))
    by_label: Dict[str, List[SweepRun]] = {}
    for run in runs:
        by_label.setdefault(run.label, []).append(run)
    rows = []
    for position, (label, group) in enumerate(by_label.items()):
        values: Dict[str, float] = {}
        for name in names:
            seen = [_number(metrics.get(run.task_id or "", {}).get(name)) for run in group]
            seen = [v for v in seen if not math.isnan(v)]
            values[name] = sum(seen) / len(seen) if seen else math.nan
        score, feasible = constrained_score(values, metric, mode, constraints)
        rows.append(
            {
                "_order": (score, position),
                "label": label,
                **{key: _cell(value) for key, value in group[0].overrides.items()},
                "n_seeds": sum(
                    1 for run in group if not math.isnan(_number(metrics.get(run.task_id or "", {}).get(metric)))
                ),
                **values,
                "feasible": feasible if not math.isnan(values[metric]) else False,
                "task_ids": ",".join(run.task_id or "" for run in group),
            }
        )
    rows.sort(key=lambda row: row.pop("_order"))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return [{"rank": row.pop("rank"), **row} for row in rows]


def _cell(value: Any) -> Any:
    return _format(value) if isinstance(value, (dict, list, tuple)) else value


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def sweeps_dir() -> str:
    """``OUTPUT_PATH/sweeps``."""
    from mars_rec.utils import files

    return os.path.join(files.OUTPUT_PATH, "sweeps")


def load_sweep(sweep: str) -> Dict[str, Any]:
    """``sweep.json`` of a sweep, by id (under :func:`sweeps_dir`) or directory path.

    :raises FileNotFoundError: when the sweep does not exist.
    """
    directory = sweep if os.path.isdir(sweep) else os.path.join(sweeps_dir(), sweep)
    path = os.path.join(directory, SWEEP_JSON)
    if not os.path.exists(path):
        raise FileNotFoundError(f"sweep {sweep!r} not found ({path} does not exist)")
    with open(path) as f:
        return json.load(f)


def run_sweep(
    runs: Sequence[SweepRun],
    train: Callable[[SweepRun], bool],
    is_done: Callable[[SweepRun], bool],
    keep_going: bool = False,
    on_start: Optional[Callable[[int, SweepRun], None]] = None,
) -> List[SweepRun]:
    """Train ``runs`` one after the other; finished runs (``is_done``) are reused.

    ``train(run)`` returns whether the run succeeded. Statuses: ``reused``,
    ``trained``, ``failed``, or ``skipped`` for the runs after a failure (unless
    ``keep_going``).
    """
    stopped = False
    for i, run in enumerate(runs, 1):
        if stopped:
            run.status = "skipped"
            continue
        if is_done(run):
            run.status = "reused"
            continue
        if on_start is not None:
            on_start(i, run)
        run.status = "trained" if train(run) else "failed"
        if run.status == "failed" and not keep_going:
            stopped = True
    return list(runs)


__all__ = [
    "SWEEP_MODES",
    "SweepRun",
    "config_hash",
    "expand_sweep",
    "flatten_grid",
    "get_dotted",
    "load_sweep",
    "parse_objective",
    "rank_configurations",
    "run_sweep",
    "set_dotted",
    "sweep_id",
    "sweeps_dir",
]
