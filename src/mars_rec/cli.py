"""Click-based CLI for mars-rec.

Exposes the framework's main entry points as ``mars-rec`` shell
commands installed by ``pip install -e .``:

- ``mars-rec run supervised`` — dispatch a
  :class:`SupervisedModelTraining` (or any task fully-qualified via
  ``--task-class``) through Luigi.
- ``mars-rec run data <module> <TaskClass>`` — run an arbitrary
  data-preparation Luigi task.
- ``mars-rec task-id`` — print the task id a ``run supervised`` would get,
  without running it.
- ``mars-rec list`` — list previously executed runs.
- ``mars-rec compare`` — paired significance tests between runs (:mod:`mars_rec.stats`).
- ``mars-rec results`` — compare per-run metrics / hyperparameters.
- ``mars-rec predict`` / ``evaluate`` — wrappers around
  :mod:`mars_rec.inference` and
  :func:`mars_rec.simulation.training.run_evaluate`.
- ``mars-rec visualize`` — render the architecture diagram of a
  trained run (see :mod:`mars_rec.visualization`).

Each command surfaces its CLI options via ``--help``; the function
docstrings below mirror those summaries so pydoc reflects the same
contract.
"""

import json
import os
import re
import subprocess
import sys
from datetime import datetime
from typing import Optional, Tuple

import click

import mars_rec

os.environ["LUIGI_CONFIG_PATH"] = os.path.join(os.path.split(mars_rec.__file__)[0], "luigi.cfg")


def _run_luigi(luigi_args, luigi_config_path=None) -> None:
    """Dispatch ``luigi`` in a subprocess and exit with its return code (see :func:`_luigi_returncode`)."""
    returncode = _luigi_returncode(luigi_args, luigi_config_path)
    if returncode != 0:
        sys.exit(returncode)


def _luigi_returncode(luigi_args, luigi_config_path=None) -> int:
    """Dispatch ``luigi`` in a subprocess and return its return code.

    Uses ``sys.executable -m luigi`` (not whatever ``luigi`` is first on
    ``PATH``) so the task runs in the same interpreter/venv as this CLI,
    and *prepends* the cwd to ``PYTHONPATH`` instead of overwriting it so
    user-provided paths (e.g. ``PYTHONPATH=src:.``) keep working. Args are
    passed as a list, so no shell quoting is involved. ``luigi_config_path``
    replaces ``LUIGI_CONFIG_PATH`` for the subprocess (see ``--config``).
    """
    env = os.environ.copy()
    if luigi_config_path:
        env["LUIGI_CONFIG_PATH"] = luigi_config_path
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([os.getcwd()] + ([existing] if existing else []))
    cmd = [sys.executable, "-m", "luigi", "--module", *luigi_args, "--local-scheduler"]
    return subprocess.run(cmd, env=env).returncode


def _import_task_class(module_path: str, class_name: str):
    """Import the dispatched Luigi task class, with the cwd on ``sys.path`` like the subprocess."""
    import importlib

    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    return getattr(importlib.import_module(module_path), class_name)


def _seed_from_args(args: Tuple[str]):
    """The ``--seed N`` / ``--seed=N`` value among forwarded task flags (``None`` when absent)."""
    for i, arg in enumerate(args):
        value = (
            arg.split("=", 1)[1]
            if arg.startswith("--seed=")
            else (args[i + 1] if arg == "--seed" and i + 1 < len(args) else None)
        )
        if value is not None:
            try:
                return int(value)
            except ValueError as e:
                raise click.BadParameter(f"--seed expects an integer, got {value!r}") from e
    return None


def _write_run_config(config_path: str, task_cls, quiet: bool = False, seed=None) -> str:
    """Validate a run file and write it as a temporary Luigi config; return its path.

    ``${run:...}`` references are resolved with ``seed`` (the run's ``--seed``), so
    each seed of ``--seeds`` depends on the referenced run with the same seed. The
    caller deletes the file. It is also registered with the in-process Luigi
    configuration so ``--no-cache`` builds the same task.
    """
    import tempfile

    import luigi.configuration

    from mars_rec.run_config import RunConfigError, load_run_config, to_luigi_config

    try:
        config = load_run_config(config_path, task_cls, seed=seed)
    except RunConfigError as e:
        raise click.UsageError(str(e)) from e
    text = to_luigi_config(config, task_cls, base_config_path=os.environ.get("LUIGI_CONFIG_PATH"))
    fd, path = tempfile.mkstemp(prefix="mars_rec_run_", suffix=".cfg")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    luigi.configuration.add_config_path(path)
    if not quiet:
        click.echo(f"Run config: {config_path} ({len(config)} parameter(s); command-line flags override it)")
    return path


def _parse_seeds(seeds: str, args: Tuple[str]) -> list:
    """Parse ``--seeds 1,2,3``; refuse duplicates and a ``--seed`` flag given alongside."""
    if any(a == "--seed" or a.startswith("--seed=") for a in args):
        raise click.UsageError("--seeds and --seed cannot be combined")
    try:
        values = [int(v) for v in seeds.split(",") if v.strip()]
    except ValueError as e:
        raise click.BadParameter(f"expected comma-separated integers, got {seeds!r}", param_hint="--seeds") from e
    if not values:
        raise click.BadParameter("no seed given", param_hint="--seeds")
    if len(set(values)) != len(values):
        raise click.BadParameter(f"duplicate seeds in {seeds!r}", param_hint="--seeds")
    return values


def _build_task(args: Tuple[str], module_path: str, class_name: str):
    """Build the task ``luigi --module <module_path> <class_name> <args>`` would run, in-process.

    Uses Luigi's own command-line parser, so flags, boolean switches and the
    task's section of the Luigi configuration (``--config`` registers it with
    :func:`_write_run_config`) resolve exactly as in the dispatched subprocess.
    Nothing is created on disk.
    """
    import contextlib
    import io

    from luigi.cmdline_parser import CmdlineParser

    task_cls = _import_task_class(module_path, class_name)
    stderr = io.StringIO()
    try:
        with (
            contextlib.redirect_stderr(stderr),
            CmdlineParser.global_instance([task_cls.get_task_family(), *args]) as cp,
        ):
            return cp.get_task_obj()
    except SystemExit as e:  # argparse rejected the flags; keep its one-line error, not the full usage
        lines = [line for line in stderr.getvalue().splitlines() if line.strip()]
        raise click.UsageError(lines[-1] if lines else f"invalid task arguments: {' '.join(args)}") from e


def _invalidate_supervised_cache(
    args: Tuple[str],
    module_path: str = "mars_rec.simulation.training",
    class_name: str = "SupervisedModelTraining",
):
    """Build the dispatched training task from CLI args and delete its cached outputs."""
    _build_task(args, module_path, class_name).invalidate_cache()
    click.echo("Cache invalidated. Re-running entire pipeline...")


def _split_task_class(task_class: str) -> Tuple[str, str]:
    if "." not in task_class:
        raise click.BadParameter(
            f"--task-class must be a fully-qualified Python path (`module.submodule.ClassName`), got {task_class!r}"
        )
    module_path, class_name = task_class.rsplit(".", 1)
    return module_path, class_name


_TASK_CLASS_OPTION = click.option(
    "--task-class",
    default="mars_rec.simulation.training.SupervisedModelTraining",
    help=(
        "Fully-qualified path of the Luigi training task to dispatch "
        "(e.g. a `SupervisedModelTraining` subclass in your project). "
        "Default is `mars_rec.simulation.training.SupervisedModelTraining`."
    ),
)

_CONFIG_OPTION = click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help=(
        "Run file (.toml, .yaml/.yml or .json) holding the task parameters. Flags given on the "
        "command line override it. See mars_rec.run_config."
    ),
)


def _get_results_dir():
    from mars_rec.utils.files import OUTPUT_PATH

    return os.path.join(OUTPUT_PATH, "models", "SupervisedModelTraining", "results")


def _resolve_run_spec(spec: str):
    """The finished task a ``run:<file>[?param=value&...]`` reference names (``click.UsageError`` otherwise)."""
    from urllib.parse import parse_qsl

    from mars_rec.run_config import RunConfigError, resolve_run_spec, split_run_spec

    try:
        task = resolve_run_spec(spec)
    except RunConfigError as e:
        raise click.UsageError(str(e)) from e
    if not task.complete():
        path, query = split_run_spec(spec)
        seed = dict(parse_qsl(query or "")).get("seed")
        train = f"mars-rec run supervised --config {path}" + (f" --seed {seed}" if seed else "")
        raise click.UsageError(
            f"{spec} resolves to task {task.task_id}, which has not finished: "
            f"{os.path.join(task.task_dir, '_SUCCESS')} does not exist. Train it with: {train}"
        )
    return task


def _task_dir_arg(task_id: str) -> str:
    """Run directory of a ``--task-id`` value: a task id, or a ``run:<file>[?...]`` reference to a finished run."""
    from mars_rec.run_config import is_run_spec

    if is_run_spec(task_id):
        task = _resolve_run_spec(task_id)
        click.echo(f"{task_id} → {task.task_id}", err=True)
        return task.task_dir
    return os.path.join(_get_results_dir(), task_id)


def _load_run(run_dir):
    """Load metadata for a single training run."""
    from mars_rec.utils.files import get_history_path, get_metadata_path, get_params_path

    params_path = get_params_path(run_dir)
    history_path = get_history_path(run_dir)

    if not os.path.exists(params_path):
        return None

    with open(params_path) as f:
        params = json.load(f)

    # Get timestamp from params.json modification time
    mtime = os.path.getmtime(params_path)
    timestamp = datetime.fromtimestamp(mtime)

    metadata_path = get_metadata_path(run_dir)
    metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path) as f:
            metadata = json.load(f)

    # Epoch metrics come from the *best* epoch (the checkpoint that was kept and
    # evaluated), not the last one, which early stopping leaves `patience`
    # epochs past it.
    best_metrics = {}
    if os.path.exists(history_path):
        import pandas as pd

        history = pd.read_csv(history_path)
        if len(history) > 0:
            best_metrics.update(_best_epoch_metrics(history, params, metadata.get("history", {})))
            best_metrics["total_epochs"] = len(history)

    # Ranking metrics from metadata.json (computed post-training)
    if metadata:
        ranking = metadata.get("ranking_metrics", {})
        for k, v in ranking.items():
            best_metrics[k] = v
        roc_auc = metadata.get("roc_auc_metrics", {})
        for k, v in roc_auc.items():
            best_metrics[k] = v

    # Validation ranking metrics of an `eval/val` evaluation, when one was written.
    from mars_rec.utils.files import get_eval_dir, get_eval_results_path

    val_eval = {}
    val_eval_path = get_eval_results_path(get_eval_dir(run_dir, "val"))
    if os.path.exists(val_eval_path):
        with open(val_eval_path) as f:
            val_eval = json.load(f).get("ranking_metrics", {}) or {}

    return {
        "task_id": os.path.basename(run_dir),
        "path": run_dir,
        "timestamp": timestamp,
        "params": params,
        "best_metrics": best_metrics,
        "val_eval": val_eval,
    }


def _best_epoch_metrics(history, params: dict, history_summary: dict) -> dict:
    """Per-epoch metrics of the best epoch.

    Uses ``metadata.json``'s ``history.best_metrics`` when present. Otherwise
    (older runs) picks the row of ``history.csv`` that is best for the run's
    ``monitor_metric`` / ``monitor_mode`` (as ``ModelCheckpoint`` does), and
    falls back to the last epoch when that column is missing.
    """
    if history_summary.get("best_metrics"):
        return dict(history_summary["best_metrics"])
    monitor = params.get("monitor_metric", "val_loss")
    row = history.iloc[-1]
    if monitor in history.columns and history[monitor].notna().any():
        from mars_rec.utils.plot import selected_epoch_row

        position = selected_epoch_row(
            history, monitor, params.get("monitor_mode", "min"), params.get("monitor_constraint", "")
        )
        row = history.iloc[position]
    return {col: row[col] for col in history.columns if col != "epoch"}


def _load_all_runs(project_filter=None):
    """Load all training runs, optionally filtered by project."""
    results_dir = _get_results_dir()
    if not os.path.isdir(results_dir):
        return []

    runs = []
    for name in os.listdir(results_dir):
        run_dir = os.path.join(results_dir, name)
        if not os.path.isdir(run_dir):
            continue
        run = _load_run(run_dir)
        if run is None:
            continue
        if project_filter and project_filter not in run["params"].get("project", ""):
            continue
        runs.append(run)

    runs.sort(key=lambda r: r["timestamp"], reverse=True)
    return runs


@click.group()
def cli():
    """``mars-rec`` — supervised training framework for recommender systems."""


@cli.group()
def run():
    """Run training tasks."""
    pass


@run.command(
    context_settings=dict(
        ignore_unknown_options=True,
    ),
    add_help_option=False,
)
@click.option(
    "--no-cache",
    is_flag=True,
    default=False,
    help="Force re-execution of the entire pipeline, ignoring cached results.",
)
@_TASK_CLASS_OPTION
@_CONFIG_OPTION
@click.option(
    "--seeds",
    default=None,
    help=(
        "Comma-separated seeds (e.g. 1,2,3): run the same configuration once per seed, one after the "
        "other. Compare them with `mars-rec results --group-seeds`."
    ),
)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def supervised(no_cache: bool, task_class: str, config_path: str, seeds: str, args: Tuple[str]):
    """Run a supervised training task (default ``SupervisedModelTraining``).

    Dispatches the configured task through Luigi with ``--local-scheduler``.
    Extra positional arguments are forwarded verbatim as Luigi parameters
    (e.g. ``--project examples.movielens.config.movielens
    --recommender-module-class ... --epochs 5``). With ``--config run.toml``
    the parameters come from the run file, and the flags override it.
    ``--seeds 1,2,3`` runs the configuration once per seed (each seed is a
    separate run with its own task id) and stops at the first failure.
    """
    module_path, class_name = _split_task_class(task_class)
    seed_list = _parse_seeds(seeds, args) if seeds else [None]
    task_cls = _import_task_class(module_path, class_name) if config_path else None
    for i, seed in enumerate(seed_list, 1):
        run_args = (*args, "--seed", str(seed)) if seed is not None else tuple(args)
        if seed is not None:
            click.echo(f"=== seed {seed} ({i}/{len(seed_list)}) ===")
        # Written per seed: ${run:...} references resolve to the referenced run with this seed.
        luigi_config_path = (
            _write_run_config(config_path, task_cls, quiet=i > 1, seed=_seed_from_args(run_args))
            if config_path
            else None
        )
        try:
            if no_cache:
                _invalidate_supervised_cache(run_args, module_path=module_path, class_name=class_name)
            _run_luigi([module_path, class_name, *run_args], luigi_config_path=luigi_config_path)
        finally:
            if luigi_config_path:
                os.remove(luigi_config_path)
    if len(seed_list) > 1:
        click.echo(f"Finished {len(seed_list)} seeds. Compare them with: mars-rec results --group-seeds")


@cli.command(
    "task-id",
    context_settings=dict(ignore_unknown_options=True),
)
@_TASK_CLASS_OPTION
@_CONFIG_OPTION
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Print a JSON object with the task id, the task directory and whether the run is complete.",
)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def task_id_cmd(task_class: str, config_path: str, as_json: bool, args: Tuple[str]):
    """Print the task id ``run supervised`` would use for the same options, without running it.

    Takes the same ``--task-class``, ``--config`` and task flags as ``run
    supervised`` (e.g. ``mars-rec task-id --config run.toml --seed 7``) and
    resolves them the same way, so the id is the one the run gets. Nothing
    is created and Luigi does not run. With ``--json`` it also prints the
    task directory and whether that run has finished (its ``_SUCCESS``
    marker, see :func:`mars_rec.utils.files.is_complete_run`).
    """
    from mars_rec.utils.files import is_complete_run

    import luigi.configuration

    module_path, class_name = _split_task_class(task_class)
    config_paths = list(type(luigi.configuration.get_config())._config_paths)
    luigi_config_path = None
    if config_path:
        luigi_config_path = _write_run_config(
            config_path, _import_task_class(module_path, class_name), quiet=True, seed=_seed_from_args(args)
        )
    try:
        task = _build_task(args, module_path, class_name)
    except click.UsageError:
        raise
    except Exception as e:  # noqa: BLE001 — Luigi raises its own errors for missing / bad parameters
        raise click.UsageError(str(e)) from e
    finally:
        if luigi_config_path:
            os.remove(luigi_config_path)
            # Drop the run file's values: ``reload()`` only adds to the parser, so rebuild it.
            parser_cls = type(luigi.configuration.get_config())
            parser_cls._config_paths[:] = config_paths
            parser_cls._instance = None
    if not as_json:
        click.echo(task.task_id)
        return
    task_dir = getattr(task, "task_dir", None)
    click.echo(
        json.dumps(
            {
                "task_id": task.task_id,
                "task_family": task.get_task_family(),
                "task_dir": task_dir,
                "complete": bool(task_dir and os.path.isdir(task_dir) and is_complete_run(task_dir)),
                "run_references": _reference_summary(task),
            },
            indent=2,
        )
    )


def _reference_summary(task) -> dict:
    """``{key: {"task_id", "task_dir", "complete", "run_references"}}`` of a task's referenced runs (recursive)."""
    from mars_rec.utils.files import is_complete_run

    out = {}
    refs = getattr(task, "run_references", None) or {}
    if not refs:
        return out
    for key, ref_task in zip(refs, task.referenced_tasks()):
        ref_dir = getattr(ref_task, "task_dir", None)
        out[key] = {
            "task_id": ref_task.task_id,
            "task_dir": ref_dir,
            "complete": bool(ref_dir and os.path.isdir(ref_dir) and is_complete_run(ref_dir)),
            "run_references": _reference_summary(ref_task),
        }
    return out


@run.command(
    context_settings=dict(
        ignore_unknown_options=True,
    ),
    add_help_option=False,
)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def data(args: Tuple[str]):
    """Run an arbitrary Luigi data-preparation task by ``module Task``.

    Useful to materialise the train/val/test CSVs without launching a
    training (e.g. ``mars-rec run data examples.movielens.data
    PrepareMovieLensDataFrame``).
    """
    _run_luigi(list(args))


def _task_defaults(task_cls) -> dict:
    """``{name: default}`` of the task's parameters that have one."""
    from luigi.parameter import MissingParameterException

    defaults = {}
    for name, param in task_cls.get_params():
        try:
            defaults[name] = param.task_value(task_cls.get_task_family(), name)  # luigi.cfg value, else default
        except MissingParameterException:
            continue
    return defaults


def _train_sweep_run(module_path: str, class_name: str, task_cls, config: dict) -> bool:
    """Train one sweep run as ``run supervised --config`` does: the run file as the task's Luigi section."""
    import tempfile

    from mars_rec.run_config import to_luigi_config

    text = to_luigi_config(config, task_cls, base_config_path=os.environ.get("LUIGI_CONFIG_PATH"))
    fd, path = tempfile.mkstemp(prefix="mars_rec_sweep_", suffix=".cfg")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    try:
        return _luigi_returncode([module_path, class_name], luigi_config_path=path) == 0
    finally:
        os.remove(path)


@cli.command("sweep")
@_TASK_CLASS_OPTION
@click.option(
    "--config", "config_path", required=True, help="Base run file (.toml/.yaml/.json), as `run supervised --config`."
)
@click.option(
    "--grid",
    "grid_path",
    required=True,
    help="Run file mapping parameters to lists of values; `recommender_extra_params.<key>` (or a nested table) "
    "for model parameters.",
)
@click.option(
    "--mode",
    type=click.Choice(["grid", "one-at-a-time"]),
    default="grid",
    show_default=True,
    help="grid: Cartesian product. one-at-a-time: the base, then one parameter varied at a time.",
)
@click.option("--seeds", default=None, help="Comma-separated seeds: every configuration is trained once per seed.")
@click.option(
    "--select",
    default=None,
    help="Validation metric at the kept epoch ranking the configurations, '<metric>[:min|max]' "
    "(default: the base's monitor_metric / monitor_mode, else val_loss:min).",
)
@click.option(
    "--constraint",
    default="",
    help="Clauses the ranking enforces on the kept epoch's metrics, e.g. 'val_exposure_tv@10<=0.1'.",
)
@click.option("--keep-going", is_flag=True, default=False, help="Continue after a failed run instead of stopping.")
@click.option("--dry-run", is_flag=True, default=False, help="Print the configurations and task ids; train nothing.")
@click.option(
    "--name", "sweep_name", default=None, help="Sweep id (default: a hash of the base, grid, mode and seeds)."
)
def sweep_cmd(task_class, config_path, grid_path, mode, seeds, select, constraint, keep_going, dry_run, sweep_name):
    """Train a grid (or one-at-a-time variations) of a base run file and rank it on validation.

    Runs go one after the other through the same code path as ``run supervised
    --config``, so their task ids are the same and finished runs are reused.
    Configurations are ranked by ``--select`` at the kept epoch (seeds averaged),
    feasible ones under ``--constraint`` first. Writes
    ``OUTPUT_PATH/sweeps/<sweep_id>/{sweep.json,sweep.csv}``; ``mars-rec results
    --sweep <sweep_id>`` lists its runs. See docs/concepts/sweeps.md.

    \b
      mars-rec sweep --config base.toml --grid sweep.toml --seeds 1,2 \\
        --select val_ndcg@10:max --constraint 'val_exposure_tv@10<=0.1'
    """

    import luigi

    import pandas as pd

    from mars_rec.run_config import (
        RunConfigError,
        load_run_config,
        read_run_config,
        resolve_run_references,
        validate_run_config,
    )
    from mars_rec.selection import parse_constraints
    from mars_rec.sweep import (
        SWEEP_CSV,
        SWEEP_JSON,
        SweepRun,
        config_hash,
        expand_sweep,
        parse_objective,
        rank_configurations,
        run_sweep,
        sweep_id,
        sweeps_dir,
    )
    from mars_rec.utils.files import is_complete_run

    module_path, class_name = _split_task_class(task_class)
    task_cls = _import_task_class(module_path, class_name)
    try:
        base = load_run_config(config_path, task_cls, resolve=False)  # references resolve per run (seed)
        grid = read_run_config(grid_path)
        seed_list = _parse_seeds(seeds, ()) if seeds else []
        if "seed" in grid:
            raise ValueError("sweep the seed with --seeds, not in the grid")
        configurations = expand_sweep(base, grid, mode, defaults=_task_defaults(task_cls))
        select = select or f"{base.get('monitor_metric', 'val_loss')}:{base.get('monitor_mode', 'min')}"
        parse_objective(select)
        parse_constraints(constraint)
        runs = []
        for label, overrides, config in configurations:
            config = validate_run_config(config, task_cls, source=f"{grid_path} ({label})")
            for seed in seed_list or [None]:
                run_config = {**config, "seed": seed} if seed is not None else dict(config)
                run_config = validate_run_config(
                    resolve_run_references(
                        run_config, task_cls, base_dir=os.path.dirname(os.path.abspath(config_path))
                    ),
                    task_cls,
                    source=f"{grid_path} ({label})",
                )
                runs.append(SweepRun(label, overrides, run_config, seed=seed))
    except (RunConfigError, ValueError) as exc:
        raise click.UsageError(str(exc)) from exc

    for run in runs:  # same task id as `run supervised --config` (validated run file → task parameters)
        task = task_cls(**run.config)
        run.task_id, run.task_dir = task.task_id, getattr(task, "task_dir", None)
    sid = sweep_name or sweep_id(task_cls.get_task_family(), base, grid, mode, seed_list)
    done = lambda run: bool(run.task_dir and os.path.isdir(run.task_dir) and is_complete_run(run.task_dir))  # noqa: E731

    n_configs = len(configurations)
    click.echo(
        f"Sweep {sid}: {n_configs} configuration(s) x {max(1, len(seed_list))} seed(s) = {len(runs)} run(s), "
        f"mode {mode}, ranked by {select}" + (f" subject to {constraint}" if constraint else "")
    )
    if dry_run:
        for run in runs:
            seed = f" seed={run.seed}" if run.seed is not None else ""
            status = "done" if done(run) else "to train"
            click.echo(f"  {run.label}{seed}  {run.task_id}  ({status})")
            click.echo("    " + json.dumps(run.overrides, sort_keys=True, default=str))
            for key, ref in _reference_summary(task_cls(**run.config)).items():
                click.echo(f"    requires {key}: {ref['task_id']} ({'done' if ref['complete'] else 'to train'})")
        return

    def train(run) -> bool:
        return _train_sweep_run(module_path, class_name, task_cls, run.config) and done(run)

    def start(i, run):
        seed = f" seed {run.seed}" if run.seed is not None else ""
        click.echo(f"=== [{i}/{len(runs)}] {run.label}{seed} → {run.task_id} ===")

    luigi.task_register.Register.clear_instance_cache()
    run_sweep(runs, train, done, keep_going=keep_going, on_start=start)

    metrics = {}
    for run in runs:
        loaded = _load_run(run.task_dir) if run.task_dir and run.status in ("trained", "reused") else None
        if loaded:
            metrics[run.task_id] = loaded["best_metrics"]
    report = [m for m in ("val_loss", "ndcg@10") if any(m in v for v in metrics.values())]
    table = pd.DataFrame(rank_configurations(runs, metrics, select, constraint, report=report))
    if "ndcg@10" in table.columns and "ndcg@10" not in {parse_objective(select)[0]}:
        table = table.rename(columns={"ndcg@10": "test_ndcg@10"})

    directory = os.path.join(sweeps_dir(), sid)
    os.makedirs(directory, exist_ok=True)
    record = {
        "sweep_id": sid,
        "task_class": task_class,
        "base_config": os.path.abspath(config_path),
        "base_config_hash": config_hash(base),
        "base": base,
        "grid_file": os.path.abspath(grid_path),
        "grid": grid,
        "mode": mode,
        "seeds": seed_list,
        "select": select,
        "constraint": constraint,
        "runs": [run.to_dict() for run in runs],
    }
    with open(os.path.join(directory, SWEEP_JSON), "w") as f:
        json.dump(record, f, indent=2, default=str)
    table.to_csv(os.path.join(directory, SWEEP_CSV), index=False)

    counts = {s: sum(r.status == s for r in runs) for s in ("trained", "reused", "failed", "skipped")}
    click.echo("\n" + ", ".join(f"{n} {s}" for s, n in counts.items() if n))
    with pd.option_context("display.max_columns", None, "display.width", None, "display.max_colwidth", 60):
        click.echo(table.drop(columns=["task_ids"]).to_string(index=False, float_format="{:.6g}".format))
    click.echo(f"\nSweep → {directory}  (mars-rec results --sweep {sid})")
    if counts["failed"]:
        sys.exit(1)


@cli.command("list")
@click.option("--project", default=None, help="Filter by project name (substring match).")
@click.option("--limit", default=20, help="Max number of runs to show.")
def list_runs(project, limit):
    """List all executed training runs."""
    runs = _load_all_runs(project_filter=project)

    if not runs:
        click.echo("No training runs found.")
        return

    runs = runs[:limit]

    # Table header
    click.echo(f"{'#':<4} {'Date':<18} {'Project':<40} {'Model':<40} {'Epochs':<8} {'Task ID'}")
    click.echo("-" * 160)

    for i, run in enumerate(runs, 1):
        p = run["params"]
        project_name = p.get("project", "?").split(".")[-1]
        model_name = p.get("recommender_module_class", "?").split(".")[-1]
        date_str = run["timestamp"].strftime("%Y-%m-%d %H:%M")
        epochs = run["best_metrics"].get("total_epochs", p.get("epochs", "?"))
        task_id = run["task_id"]

        click.echo(f"{i:<4} {date_str:<18} {project_name:<40} {model_name:<40} {epochs:<8} {task_id}")

    click.echo(f"\nTotal: {len(runs)} run(s)")


@cli.command("results")
@click.option("--project", default=None, help="Filter by project name (substring match).")
@click.option(
    "--metric",
    multiple=True,
    help="Metrics to display (e.g. --metric val_loss --metric val_binary_accuracy). Shows all if omitted.",
)
@click.option("--sort-by", default=None, help="Sort results by this metric (ascending).")
@click.option("--limit", default=20, help="Max number of runs to show.")
@click.option(
    "--params", multiple=True, help="Extra params to display as columns (e.g. --params learning_rate --params epochs)."
)
@click.option(
    "--group-seeds",
    is_flag=True,
    default=False,
    help="Aggregate runs whose parameters differ only in `seed`: mean ± std per metric and the number of seeds.",
)
@click.option(
    "--pareto",
    default=None,
    help="Trade-off mode: the runs on the Pareto front of '<metric>:<max|min>,...' "
    "(e.g. 'ndcg@10:max,exposure_tv@10:min') on the --select-on split, reported on test.",
)
@click.option(
    "--budget",
    default=None,
    help="Trade-off mode: per group, the best --objective among the runs meeting each bound of "
    "'<metric><op><v1>,<v2>,...' (e.g. 'exposure_tv@10<=0.2,0.1,0.05') on the --select-on split, reported on test.",
)
@click.option("--objective", default="ndcg@10:max", show_default=True, help="With --budget: '<metric>[:max|min]'.")
@click.option(
    "--select-on",
    type=click.Choice(["val", "test"]),
    default="val",
    show_default=True,
    help="Split the trade-off choice is made on. 'test' is optimistic (selection on the reported split).",
)
@click.option(
    "--group-by",
    default=None,
    help="With --budget / --pareto: a params key (also inside recommender_extra_params), or 're:<pattern>' "
    "matched on the run label '<model> <extra params>' (first group, else the match). One selection per group.",
)
@click.option("--plot", "plot_path", default=None, help="With --pareto: write the front (first two objectives) here.")
@click.option("--sweep", "sweep_name", default=None, help="Only the runs of this sweep (id or directory, see `sweep`).")
@click.option(
    "--include-rerank-grids",
    "rerank_grids",
    is_flag=False,
    flag_value="all",
    default=None,
    help="With --budget / --pareto: every configuration of the runs' reranker grids "
    "(eval/<name>/rerank/summary.csv, `evaluate --reranker-grid`) becomes a candidate, grouped as "
    "'<run group>/<grid family>'. Optionally a grid name (default: every grid).",
)
@click.option(
    "--grid-group",
    type=click.Choice(["run", "family"]),
    default="run",
    show_default=True,
    help="With --include-rerank-grids: group a grid configuration by '<run group>/<family>' (run) or by its "
    "family alone (family: one selection per method over every base run). Run rows keep their --group-by group.",
)
@click.option(
    "--family-map",
    default=None,
    help="With --budget / --pareto: rename groups, 'regex=label,...' (first full match wins), e.g. "
    "'fairco_mix.*=FairCo (mix)'; groups mapped to one label are selected together.",
)
@click.option(
    "--include-identity",
    is_flag=True,
    help="With --include-rerank-grids: a run whose grid has an 'identity' row (the model's own ranking) is a "
    "candidate through that row instead of its run row: same validation queries as the grid configurations, "
    "and the grid's cut-offs (e.g. @1 when training tracked only @10). Kept in the run's own group.",
)
def results(
    project,
    metric,
    sort_by,
    limit,
    params,
    group_seeds,
    pareto,
    budget,
    objective,
    select_on,
    group_by,
    plot_path,
    sweep_name,
    rerank_grids,
    grid_group,
    family_map,
    include_identity,
):
    """Compare results across training runs.

    Epoch metrics (``loss``, ``val_loss``, …) are those of the best epoch, the
    checkpoint that was kept. With ``--group-seeds`` runs that differ only in
    ``seed`` are averaged into one row (``mean ± std``, ``n_seeds``); sorting
    uses the mean.

    \b
    Trade-off mode (see docs/concepts/evaluation.md):
      mars-rec results --pareto ndcg@10:max,exposure_tv@10:min --plot pareto.svg
      mars-rec results --budget 'exposure_tv@10<=0.2,0.1,0.05' --objective ndcg@10:max --group-by method
    """
    import pandas as pd

    runs = _load_all_runs(project_filter=project)
    if sweep_name:
        from mars_rec.sweep import load_sweep

        try:
            task_ids = {r["task_id"] for r in load_sweep(sweep_name)["runs"] if r.get("task_id")}
        except FileNotFoundError as exc:
            raise click.UsageError(str(exc)) from exc
        runs = [r for r in runs if r["task_id"] in task_ids]

    if pareto or budget:
        try:
            _tradeoff_report(
                runs,
                pareto=pareto,
                budget=budget,
                objective=objective,
                select_on=select_on,
                group_by=group_by,
                group_seeds=group_seeds,
                plot_path=plot_path,
                limit=limit,
                rerank_grids=rerank_grids,
                grid_group=grid_group,
                family_map=family_map,
                include_identity=include_identity,
            )
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
        return
    if plot_path or group_by or rerank_grids or family_map or grid_group != "run" or include_identity:
        raise click.UsageError(
            "--plot / --group-by / --include-rerank-grids / --grid-group / --family-map / --include-identity "
            "need --pareto or --budget."
        )

    if not runs:
        click.echo("No training runs found.")
        return

    from mars_rec.run_config import configuration_key

    # Build comparison table
    rows = []
    for run in runs:
        p = run["params"]
        row = {
            "date": run["timestamp"].strftime("%Y-%m-%d %H:%M"),
            "project": p.get("project", "?").split(".")[-1],
            "model": p.get("recommender_module_class", "?").split(".")[-1],
            "epochs": run["best_metrics"].get("total_epochs", p.get("epochs", "?")),
            "lr": p.get("learning_rate"),
            "batch_size": p.get("batch_size"),
            "loss_fn": p.get("loss_function"),
            "optimizer": p.get("optimizer"),
        }

        # Add extra params (also search inside recommender_extra_params)
        extra = p.get("recommender_extra_params", {})
        for param in params:
            if param in p:
                row[param] = p[param]
            elif param in extra:
                row[param] = extra[param]
            else:
                row[param] = "?"

        # Add metrics
        for k, v in run["best_metrics"].items():
            if k == "total_epochs":
                continue
            if metric and k not in metric:
                continue
            if isinstance(v, float):
                row[k] = round(v, 6)
            else:
                row[k] = v

        row["task_id"] = run["task_id"]
        row["_group"] = configuration_key(p) if group_seeds else run["task_id"]
        row["_seed"] = p.get("seed")
        rows.append(row)

    df = pd.DataFrame(rows)
    if group_seeds:
        df = _group_seeds(df)
    df = df.drop(columns=[c for c in ("_group", "_seed") if c in df.columns])

    if sort_by and sort_by in df.columns:
        key = (lambda col: col.map(_sort_value)) if group_seeds else None
        df = df.sort_values(sort_by, ascending=True, key=key).reset_index(drop=True)

    df = df.head(limit)
    df.index = range(1, len(df) + 1)
    df.index.name = "#"

    # Separate into config cols and metric cols for display
    config_cols = ["date", "project", "model", "epochs", "lr", "batch_size", "loss_fn", "optimizer"]
    config_cols += list(params) + (["n_seeds", "seeds"] if group_seeds else [])
    metric_cols = [c for c in df.columns if c not in config_cols and c != "task_id"]

    display_cols = [c for c in config_cols if c in df.columns] + metric_cols + ["task_id"]

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    pd.set_option("display.max_colwidth", 30)

    table = df[display_cols]
    if group_seeds:  # pandas would print a _MeanStd as a plain float
        table = table.map(lambda v: str(v) if isinstance(v, _MeanStd) else v)
    click.echo(table.to_string())
    if group_seeds:
        click.echo(f"\nTotal: {len(df)} configuration(s), {int(df['n_seeds'].sum())} run(s)")
    else:
        click.echo(f"\nTotal: {len(df)} run(s)")


def _run_label(params: dict) -> str:
    """``<model class> <recommender_extra_params as JSON>``: what ``--group-by re:...`` matches."""
    model = params.get("recommender_module_class", "?").split(".")[-1]
    return f"{model} {json.dumps(params.get('recommender_extra_params', {}) or {}, sort_keys=True, default=str)}"


def _run_group(params: dict, group_by) -> str:
    if not group_by:
        return params.get("recommender_module_class", "?").split(".")[-1]
    if group_by.startswith("re:"):
        match = re.search(group_by[3:], _run_label(params))
        if not match:
            return "(no match)"
        return match.group(1) if match.groups() and match.group(1) is not None else match.group(0)
    extra = params.get("recommender_extra_params", {}) or {}
    value = params.get(group_by, extra.get(group_by, "?"))
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)


def _rerank_grid_summaries(run_dir: str, name: str):
    """``[(grid name, summary DataFrame)]`` of a run's reranker grids (``name="all"``: every one)."""
    import pandas as pd

    from mars_rec.utils.files import EVAL_DIR

    root = os.path.join(run_dir, EVAL_DIR)
    names = sorted(os.listdir(root)) if os.path.isdir(root) else []
    if name != "all":
        names = [n for n in names if n == name]
    out = []
    for grid in names:
        path = os.path.join(root, grid, "rerank", "summary.csv")
        if os.path.exists(path):
            out.append((grid, pd.read_csv(path)))
    return out


def _tradeoff_frame(runs, metrics, group_by, group_seeds, rerank_grids=None, grid_group="run", include_identity=False):
    """One row per run (or per configuration with ``group_seeds``): ``val:<m>`` / ``test:<m>`` columns.

    With ``rerank_grids``, the runs' reranker-grid configurations are added as rows
    (:func:`mars_rec.tradeoff.grid_rows`), grouped by ``<run group>/<family>``, or
    by family alone with ``grid_group="family"``. With ``include_identity`` a run
    whose grid has an ``identity`` row is represented by that row (one per grid)
    instead of its run row; ``frame.attrs["replaced_runs"]`` counts those runs.
    """
    import pandas as pd

    from mars_rec.tradeoff import aggregate_seeds, grid_rows, split_metrics
    from mars_rec.run_config import configuration_key

    if group_by and group_by.startswith("re:"):
        try:
            re.compile(group_by[3:])
        except re.error as exc:
            raise ValueError(f"--group-by {group_by!r}: {exc}") from exc
    rows = []
    replaced = 0
    replaced_by_config = {}  # configuration -> set of "replaced" flags of its seeds
    for run in runs:
        p = run["params"]
        run_row = {
            "task_id": run["task_id"],
            "group": _run_group(p, group_by),
            "_config": configuration_key(p) if group_seeds else run["task_id"],
            "source": "run",
            "base": run["task_id"],
            "config": "(model score)",
            **split_metrics(run["best_metrics"], run.get("val_eval"), metrics),
        }
        extra = []
        if rerank_grids:
            for grid, summary in _rerank_grid_summaries(run["path"], rerank_grids):
                extra.extend(
                    grid_rows(
                        summary,
                        metrics,
                        run["task_id"],
                        run_row["group"],
                        run_row["_config"],
                        grid,
                        include_identity=include_identity,
                        group_by_family=grid_group == "family",
                    )
                )
        has_identity = any(r["source"] == "identity" for r in extra)
        if not has_identity:
            rows.append(run_row)
        replaced += has_identity
        if include_identity and group_seeds:
            replaced_by_config.setdefault(run_row["_config"], set()).add(has_identity)
        rows.extend(extra)
    mixed = [key for key, flags in replaced_by_config.items() if len(flags) > 1]
    if mixed:
        click.echo(
            f"Warning: {len(mixed)} configuration(s) have seeds with and without a grid identity row; their seeds "
            "are not merged (the run rows and the identity rows use different validation queries).",
            err=True,
        )
    frame = pd.DataFrame(rows)
    if group_seeds and len(frame):
        frame = aggregate_seeds(frame, "_config")
    frame.attrs["replaced_runs"] = replaced
    return frame


def _fmt(value, std=None) -> str:
    if value is None or value != value:
        return "—"
    if std is not None and std == std:
        return f"{value:.4f} ± {std:.4f}"
    return f"{value:.4f}"


def _cell(row, col):
    return _fmt(row.get(col), row.get(f"{col}_std"))


def _tradeoff_report(
    runs,
    pareto,
    budget,
    objective,
    select_on,
    group_by,
    group_seeds,
    plot_path,
    limit,
    rerank_grids=None,
    grid_group="run",
    family_map=None,
    include_identity=False,
):
    """``mars-rec results --pareto / --budget``."""
    import pandas as pd

    with pd.option_context("display.max_colwidth", None, "display.width", None, "display.max_columns", None):
        _tradeoff_report_body(
            runs,
            pareto,
            budget,
            objective,
            select_on,
            group_by,
            group_seeds,
            plot_path,
            limit,
            rerank_grids,
            grid_group,
            family_map,
            include_identity,
        )


def _tradeoff_report_body(
    runs,
    pareto,
    budget,
    objective,
    select_on,
    group_by,
    group_seeds,
    plot_path,
    limit,
    rerank_grids=None,
    grid_group="run",
    family_map=None,
    include_identity=False,
):
    import pandas as pd

    from mars_rec.tradeoff import (
        budget_selection,
        column,
        map_groups,
        pareto_front,
        parse_family_map,
        parse_budget,
        parse_objective,
        parse_objectives,
    )

    if pareto and budget:
        raise ValueError("--pareto and --budget are separate reports: pass one of them.")
    if plot_path and not pareto:
        raise ValueError("--plot draws the Pareto front: it needs --pareto.")
    if grid_group != "run" and not rerank_grids:
        raise ValueError("--grid-group groups reranker-grid configurations: it needs --include-rerank-grids.")
    if include_identity and not rerank_grids:
        raise ValueError("--include-identity uses the reranker grids' identity rows: it needs --include-rerank-grids.")
    mapping = parse_family_map(family_map)
    objectives = parse_objectives(pareto) if pareto else [parse_objective(objective)]
    budget_spec = parse_budget(budget) if budget else None
    metrics = [m for m, _ in objectives] + ([budget_spec.metric] if budget_spec else [])
    if not runs:
        click.echo("No training runs found.")
        return
    frame = _tradeoff_frame(
        runs, list(dict.fromkeys(metrics)), group_by, group_seeds, rerank_grids, grid_group, include_identity
    )
    replaced = frame.attrs.get("replaced_runs", 0)
    if mapping and len(frame):
        frame["group"], unmatched = map_groups(frame["group"], mapping)
        for pattern in unmatched:
            click.echo(f"Warning: --family-map pattern {pattern!r} matches no group", err=True)
    if rerank_grids:
        n_grid = int((frame["source"] == "grid").sum())
        if not n_grid and not replaced:
            raise ValueError(
                f"no reranker grid {'' if rerank_grids == 'all' else repr(rerank_grids) + ' '}in the listed runs "
                "(mars-rec evaluate --reranker-grid writes eval/<name>/rerank/summary.csv)"
            )
        click.echo(
            f"{n_grid} reranker-grid configuration(s) included. Their validation metrics come from the grid's "
            "validation evaluation (sample_size_eval queries), the runs' from the kept epoch "
            "(val_ranking_sample_size queries).\n"
        )
        if include_identity:
            click.echo(
                f"{replaced} run(s) represented by their grid's identity row instead of the run row "
                "(same validation queries as the grid configurations).\n"
            )
        if grid_group == "family":
            click.echo(
                "Grid configurations grouped by family across base runs: each group chooses among more "
                "candidates, so its validation value is more optimistic; the test values are unbiased.\n"
            )
    other = "test"  # the chosen runs are always reported on test
    if select_on == "test":
        click.echo("WARNING: selecting on the test split; the reported test numbers are optimistic.\n")
    else:
        dropped = int(frame[[column("val", m) for m in metrics]].isna().any(axis=1).sum())
        if dropped:
            click.echo(
                f"{dropped} run(s) without validation ranking metrics left out (train with a val_<metric> "
                "monitor or monitor_constraint so the kept epoch has them).\n"
            )

    if pareto:
        front = pareto_front(frame, objectives, select_on)
        shown = pd.DataFrame(
            {
                "group": front["group"],
                **{
                    f"{m} ({split})": [_cell(r, column(split, m)) for _, r in front.iterrows()]
                    for m, _ in objectives
                    for split in dict.fromkeys((select_on, other))
                },
                "task_id": front["task_id"],
            }
        ).head(limit)
        shown.index = range(1, len(shown) + 1)
        goals = ", ".join(f"{m} {mode}" for m, mode in objectives)
        n_complete = int(frame[[column(select_on, m) for m, _ in objectives]].notna().all(axis=1).sum())
        click.echo(f"Pareto front ({goals}) selected on {select_on}: {len(front)} of {n_complete} run(s)")
        click.echo(shown.to_string())
        if plot_path:
            from mars_rec.utils.plot import plot_pareto_front

            fig = plot_pareto_front(frame, front, objectives, select_on)
            fig.savefig(plot_path)
            click.echo(f"\nPlot → {plot_path}")
        return

    (metric, mode), con = objectives[0], budget_spec.metric
    table = budget_selection(frame, (metric, mode), budget_spec, select_on)
    cells = {}
    for _, row in table.iterrows():
        text = "—"
        if row["feasible"]:
            text = f"{_cell(row, column(other, metric))} ({con} {_cell(row, column(other, con))})"
        cells.setdefault(row["group"], {})[row["budget"]] = text
    wide = pd.DataFrame.from_dict(cells, orient="index")[[budget_spec.label(b) for b in budget_spec.bounds]]
    wide.index.name = "group"
    click.echo(
        f"Best {metric} ({mode}) per group under {con} budgets, chosen on {select_on}; "
        f"cells: {other} {metric} ({other} {con}). — = no run meets the budget on {select_on}."
    )
    click.echo(wide.to_string())
    chosen = table[table["feasible"]].copy()
    if len(chosen):
        test_obj = column(other, metric)
        order = {b: i for i, b in enumerate(budget_spec.label(b) for b in budget_spec.bounds)}
        chosen["rank"] = chosen.groupby("budget")[test_obj].rank(ascending=mode == "min", method="min").astype(int)
        chosen = chosen.sort_values(
            ["budget", "rank", "group"], key=lambda c: c.map(order) if c.name == "budget" else c
        )
        chosen[f"{metric} ({other})"] = [_cell(r, test_obj) for _, r in chosen.iterrows()]
        cols = ["budget", "rank", "group", f"{metric} ({other})", "task_id"]
        cols += [c for c in ("base", "config") if c in chosen.columns]
        click.echo(f"\nChosen runs: chosen on {select_on}, ranked by {other} {metric} among the feasible groups")
        click.echo(chosen[cols].to_string(index=False))


class _MeanStd(float):
    """A mean that prints as ``mean ± std`` and sorts as the mean."""

    def __new__(cls, mean: float, std: float, digits: int = 6):
        obj = super().__new__(cls, mean)
        obj.std, obj.digits = std, digits
        return obj

    def __str__(self) -> str:
        if self.std != self.std:  # NaN: a single seed
            return f"{float(self):.{self.digits}g}"
        return f"{float(self):.4f} ± {self.std:.4f}"

    __repr__ = __str__


def _sort_value(value):
    return float(value) if isinstance(value, (int, float)) else float("inf")


def _group_seeds(df):
    """One row per configuration: numeric metrics as mean ± std over its seeds."""
    import pandas as pd

    fixed = {"date", "project", "model", "lr", "batch_size", "loss_fn", "optimizer", "task_id", "_group", "_seed"}
    grouped = []
    for _, group in df.groupby("_group", sort=False):
        row = group.iloc[0].to_dict()  # newest run first (runs are sorted by date)
        row["n_seeds"] = len(group)
        row["seeds"] = ",".join(str(s) for s in sorted(group["_seed"].dropna().tolist()))
        row["task_id"] = group["task_id"].iloc[0] + (f" (+{len(group) - 1})" if len(group) > 1 else "")
        for col in group.columns:
            if col in fixed:
                continue
            values = pd.to_numeric(group[col], errors="coerce")
            if values.notna().all() and group[col].map(lambda v: isinstance(v, (int, float))).all():
                if values.nunique() == 1:  # same on every seed (e.g. epochs without early stopping)
                    continue
                row[col] = _MeanStd(values.mean(), values.std(ddof=1) if len(values) > 1 else float("nan"))
        grouped.append(row)
    return pd.DataFrame(grouped, dtype=object)  # object dtype keeps the _MeanStd values (float64 drops std)


def _parse_reranker_params(ctx, param, value):
    """``--reranker-params`` JSON → dict."""
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise click.BadParameter(f"not valid JSON: {exc}", param_hint="--reranker-params")
    if not isinstance(parsed, dict):
        raise click.BadParameter("must be a JSON object", param_hint="--reranker-params")
    return parsed


def _reranker_options(fn):
    """``--reranker`` / ``--reranker-params`` / ``--rerank-depth`` (see :mod:`mars_rec.reranking`)."""
    fn = click.option(
        "--rerank-depth",
        default=100,
        type=click.IntRange(min=1),
        show_default=True,
        help="Model candidates handed to the reranker per query.",
    )(fn)
    fn = click.option(
        "--reranker-params",
        default=None,
        callback=_parse_reranker_params,
        help='Reranker keyword arguments as a JSON object, e.g. \'{"similarity_column": "genre", "lambda_": 0.7}\'.',
    )(fn)
    fn = click.option(
        "--reranker",
        default=None,
        help="Dotted path of a mars_rec.reranking.Reranker subclass applied to the model's top candidates "
        "(e.g. mars_rec.reranking.MMRReranker).",
    )(fn)
    return fn


def _load_per_query(task_id: str, eval_name: str, grid_config: Optional[Tuple[str, str]] = None):
    """``eval/<eval_name>/per_query.parquet`` of a run, as a DataFrame.

    With ``grid_config=(split, config)``, the file of one configuration of a reranker
    grid: ``eval/<eval_name>/rerank/<split>/<config>/per_query.parquet``.
    """
    import pandas as pd

    from mars_rec.utils.files import get_eval_dir, get_per_query_path

    task_dir = _run_dir(task_id)
    eval_dir = get_eval_dir(task_dir, eval_name)
    if grid_config is not None:
        eval_dir = os.path.join(eval_dir, "rerank", *grid_config)
    path = get_per_query_path(eval_dir)
    if not os.path.exists(path):
        hint = (
            f"mars-rec evaluate --task-id {task_id} --reranker-grid <grid> --name {eval_name}"
            if grid_config is not None
            else f"mars-rec evaluate --task-id {task_id} --ranking-metrics"
        )
        raise click.UsageError(
            f"{path} does not exist: run {task_id} has no per-query ranking metrics for eval {eval_name!r}. "
            f"Re-run: {hint}"
        )
    frame = pd.read_parquet(path)
    if frame.duplicated(["user", "query"]).any():
        raise click.UsageError(f"{path}: duplicated (user, query) rows")
    return frame.set_index(["user", "query"])


def _align_per_query(frames: dict, intersect: bool):
    """Restrict every run to the same (user, query) rows, in the same order; check the ground truth."""
    names = list(frames)
    common = frames[names[0]].index
    for name in names[1:]:
        common = common.intersection(frames[name].index)
    for name in names:
        extra = len(frames[name].index) - len(common)
        if extra and not intersect:
            raise click.UsageError(
                f"the runs were not evaluated on the same queries: {extra} of the {len(frames[name])} queries of "
                f"{name} are not in every other run (different test split, sample_size_eval or seed?). "
                "Pass --intersect to compare on the shared queries only."
            )
    if len(common) == 0:
        raise click.UsageError("the runs have no query in common")
    common = common.sort_values()
    aligned = {name: frames[name].loc[common] for name in names}
    reference = aligned[names[0]]["relevant"].to_numpy()
    for name in names[1:]:
        differs = int((aligned[name]["relevant"].to_numpy() != reference).sum())
        if differs:
            raise click.UsageError(
                f"{differs} queries have different relevant items in {names[0]} and {name}: "
                "the runs were evaluated on different data"
            )
    return aligned


@cli.command("compare")
@click.option(
    "--task-ids",
    default=None,
    help="Comma-separated task ids or 'run:<file>[?seed=N]' references (two or more), compared pairwise. "
    "With --grid: the one run whose grid to compare.",
)
@click.option(
    "--units",
    default=None,
    help="Instead of --task-ids: comma-separated runs and / or reranker-grid configurations of any run, "
    "'<run>' (eval --eval) or '<run>:<grid>/<config>' (on --grid-split), compared pairwise; "
    "<run> is a task id or a 'run:<file>[?seed=N]' reference. A ';'-joined group of units "
    "(one per seed, paired by position) is pooled into one test.",
)
@click.option(
    "--metric",
    "metrics",
    multiple=True,
    default=("ndcg@10",),
    show_default=True,
    help="Per-query ranking metric (ndcg, hit_rate, recall, precision, mrr, map @k); repeat for several.",
)
@click.option("--eval", "eval_name", default="test", show_default=True, help="Evaluation name (eval/<name>/).")
@click.option(
    "--test",
    "test_name",
    type=click.Choice(["bootstrap", "permutation"]),
    default="bootstrap",
    show_default=True,
    help="Paired test behind the p-value (the interval is always the paired bootstrap one).",
)
@click.option("--n-resamples", default=10_000, show_default=True, type=int, help="Bootstrap / permutation resamples.")
@click.option("--level", default=0.95, show_default=True, type=float, help="Confidence level of the interval.")
@click.option("--seed", default=0, show_default=True, type=int, help="Seed of the resampling.")
@click.option(
    "--by",
    type=click.Choice(["user", "query"]),
    default="user",
    show_default=True,
    help="Paired unit: users (queries averaged per user first, like the reported metrics) or queries.",
)
@click.option("--holm", is_flag=True, default=False, help="Add Holm-Bonferroni adjusted p-values (all comparisons).")
@click.option(
    "--intersect", is_flag=True, default=False, help="Compare on the queries every run has, instead of failing."
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Print the results as JSON.")
@click.option(
    "--grid",
    "grid_name",
    default=None,
    help="Compare configurations of a reranker grid of one run (eval/<grid>/rerank/), see --configs.",
)
@click.option("--configs", default=None, help="With --grid: comma-separated configuration names (two or more).")
@click.option(
    "--group-seeds",
    is_flag=True,
    default=False,
    help="Pool seeds: every run expands to the finished runs of its configuration (all seeds), "
    "paired by seed, and one pooled test is run per pair.",
)
@click.option(
    "--target",
    default=None,
    help="Matched mode: the unit under test ('<run>' or '<run>:<grid>/<config>'), compared against the "
    "--against grid configuration chosen at its --match level.",
)
@click.option(
    "--against",
    default=None,
    help="Matched mode: a baseline reranker grid '<run>:<grid>[/<family>]' (every family but identity "
    "when no family is given).",
)
@click.option(
    "--match",
    "match_spec",
    default=None,
    help="Matched mode: '<metric><op>target[,...]' (or a number instead of target), checked on --select-on, "
    "e.g. 'exposure_tv@1<=target'.",
)
@click.option(
    "--objective",
    default="ndcg@10:max",
    show_default=True,
    help="Matched mode: '<metric>[:max|min]' the baseline configuration is chosen by, among the matched ones.",
)
@click.option(
    "--select-on",
    type=click.Choice(["val", "test"]),
    default="val",
    show_default=True,
    help="Matched mode: split the match and the choice are made on ('test' is optimistic).",
)
@click.option(
    "--grid-split",
    type=click.Choice(["val", "test"]),
    default="test",
    show_default=True,
    help="With --grid: the split whose per-query metrics are compared.",
)
def compare(
    task_ids,
    units,
    metrics,
    eval_name,
    test_name,
    n_resamples,
    level,
    seed,
    by,
    holm,
    intersect,
    as_json,
    grid_name,
    configs,
    grid_split,
    group_seeds,
    target,
    against,
    match_spec,
    objective,
    select_on,
):
    """Paired significance tests between runs evaluated on the same test queries.

    Reads ``eval/<eval>/per_query.parquet`` of each run (written by the test
    evaluation when ``ranking_metrics`` is on), aligns the queries, averages
    each run per user and tests the per-user differences. For every pair
    ``(A, B)`` in the order given and every metric it prints the means, the
    difference ``B - A`` with its paired bootstrap interval, and the two-sided
    p-value. Runs evaluated on different queries are refused (see
    ``--intersect``). See :mod:`mars_rec.stats`.

    With ``--grid NAME --configs a,b``, the units compared are configurations of
    one run's reranker grid (``mars-rec evaluate --reranker-grid``), on the
    ``--grid-split`` queries. With ``--units``, runs and grid configurations of
    different runs can be mixed (``<task_id>`` and ``<task_id>:<grid>/<config>``),
    as long as their query sets match.

    Every run can be named by its task id or by a ``run:<file>[?param=value&...]``
    reference to a finished run (e.g. ``run:configs/a.toml?seed=7:grid/mmr``).

    Seeds can be pooled: a unit of ``--units`` may be a ``;``-joined group of
    units, one per seed (``"a42;a7,b42;b7"``, the i-th of each group paired
    together), and ``--group-seeds`` expands every run to all finished runs of its
    configuration, paired by ``seed``. Each seed pair is aligned as above; a user's
    (or query's) values are averaged over the seeds that evaluate it, and one paired
    test runs on these means, so a small effect with the same sign in every seed is
    not split into several underpowered tests. The interval covers the sampling of
    users for this set of seeds, not the variation between training seeds.

    Matched mode (``--target``, ``--against``, ``--match``): compare a method with a
    post-processing baseline **at the same level** of a constraint metric. Per
    family of the baseline grid, the configuration with the best ``--objective``
    among those meeting ``--match`` against the target's own value is chosen on
    ``--select-on`` (val), then the pair is tested on test (A = baseline, B = target).
    With ``--group-seeds``, one configuration is chosen per seed and the test is pooled.
    """
    if target is not None or against is not None or match_spec is not None:
        if target is None or against is None or match_spec is None:
            raise click.UsageError("the matched mode needs --target, --against and --match")
        if task_ids is not None or units is not None or grid_name is not None or configs is not None:
            raise click.UsageError("--target / --against replace --task-ids, --units and --grid")
        return _compare_matched(
            target, against, match_spec, objective, select_on, metrics, eval_name, group_seeds,
            test_name, n_resamples, level, seed, by, holm, intersect, as_json,
        )  # fmt: skip
    if (task_ids is None) == (units is None):
        raise click.UsageError("give either --task-ids or --units")
    if units is not None or group_seeds:
        if grid_name is not None or configs is not None:
            raise click.UsageError(
                "--units names grid configurations itself ('<task_id>:<grid>/<config>'): drop --grid"
                if units is not None
                else "--group-seeds does not apply to --grid: use --units '<run>:<grid>/<config>' --group-seeds"
            )
        hint = "--units" if units is not None else "--task-ids"
        if units is not None:
            groups = [[e.strip() for e in u.split(";") if e.strip()] for u in units.split(",") if u.strip()]
        else:
            groups = [[t.strip()] for t in task_ids.split(",") if t.strip()]
        ids = [";".join(g) for g in groups]
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise click.BadParameter(f"give two or more distinct {'units' if units else 'task ids'}", param_hint=hint)
        if group_seeds:
            if any(len(g) > 1 for g in groups):
                raise click.BadParameter(
                    "--group-seeds finds the seeds itself: give one unit per side", param_hint=hint
                )
            groups = _seed_groups([g[0] for g in groups])
        else:
            _check_group_seeds(groups)
        aligned = [
            _align_per_query({ids[i]: _load_unit(g[s], eval_name, grid_split) for i, g in enumerate(groups)}, intersect)
            for s in range(len(groups[0]))
        ]
        return _compare_aligned(aligned, ids, metrics, test_name, n_resamples, level, seed, by, holm, as_json)
    ids = [t.strip() for t in task_ids.split(",") if t.strip()]
    if grid_name is not None:
        if len(ids) != 1:
            raise click.BadParameter("--grid compares the configurations of one run", param_hint="--task-ids")
        run = ids[0]
        ids = [c.strip() for c in (configs or "").split(",") if c.strip()]
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise click.BadParameter("give two or more distinct configuration names", param_hint="--configs")
        frames = {c: _load_per_query(run, grid_name, (grid_split, c)) for c in ids}
    else:
        if configs is not None:
            raise click.BadParameter("--configs needs --grid", param_hint="--configs")
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise click.BadParameter("give two or more distinct task ids", param_hint="--task-ids")
        frames = {t: _load_per_query(t, eval_name) for t in ids}
    aligned = _align_per_query(frames, intersect)
    return _compare_aligned([aligned], ids, metrics, test_name, n_resamples, level, seed, by, holm, as_json)


def _run_dir(task_id: str) -> str:
    """Directory of a run named by a task id, a run directory or a ``run:`` reference."""
    from mars_rec.run_config import is_run_spec

    if is_run_spec(task_id):
        return _resolve_run_spec(task_id).task_dir
    task_dir = task_id if os.path.isdir(task_id) else os.path.join(_get_results_dir(), task_id)
    if not os.path.isdir(task_dir):
        raise click.UsageError(f"run {task_id!r} not found under {_get_results_dir()}")
    return task_dir


def _unit_seed(unit: str):
    """The training ``seed`` of a compare unit's run (``None`` when its params.json lacks one)."""
    from mars_rec.utils.files import get_params

    try:
        return get_params(_run_dir(_split_unit(unit)[0])).get("seed")
    except (OSError, ValueError):
        return None


def _check_group_seeds(groups) -> None:
    """``;``-joined groups: same length, and warn when the i-th units of the groups have different seeds."""
    lengths = {len(g) for g in groups}
    if len(lengths) > 1:
        raise click.BadParameter(
            f"the ';'-joined groups have different lengths ({', '.join(str(len(g)) for g in groups)}): "
            "give one unit per seed on every side, in the same seed order",
            param_hint="--units",
        )
    if len(groups[0]) < 2:
        return
    for position in range(len(groups[0])):
        seeds = [_unit_seed(g[position]) for g in groups]
        if len(set(seeds)) > 1:
            click.echo(
                f"Warning: position {position + 1} pairs runs with different seeds ({seeds}); "
                "list the units of every group in the same seed order",
                err=True,
            )


def _seed_groups(units) -> list:
    """``--group-seeds``: every unit → its runs of every seed (same ``configuration_key``), paired by seed.

    Seeds missing on one side are dropped with a warning.
    """
    from mars_rec.run_config import configuration_key
    from mars_rec.utils.files import get_params, is_complete_run

    results = _get_results_dir()
    by_key: dict = {}
    for name in sorted(os.listdir(results)) if os.path.isdir(results) else []:
        task_dir = os.path.join(results, name)
        try:
            if not is_complete_run(task_dir):
                continue
            params = get_params(task_dir)
        except (OSError, ValueError):
            continue
        by_key.setdefault(configuration_key(params), {}).setdefault(params.get("seed"), name)
    expanded = []
    for unit in units:
        run, grid_config = _split_unit(unit)
        key = configuration_key(get_params(_run_dir(run)))
        suffix = f":{grid_config}" if grid_config else ""
        expanded.append({s: f"{name}{suffix}" for s, name in by_key.get(key, {}).items()})
    common = set.intersection(*(set(e) for e in expanded))
    for unit, runs in zip(units, expanded):
        dropped = sorted(set(runs) - common, key=str)
        if dropped:
            click.echo(f"Warning: {unit}: seed(s) {dropped} have no counterpart on every side; dropped", err=True)
    if not common:
        raise click.UsageError(f"no seed is shared by every side ({[sorted(e, key=str) for e in expanded]})")
    seeds = sorted(common, key=str)
    click.echo(f"Pooling {len(seeds)} seed(s): {', '.join(map(str, seeds))}", err=True)
    return [[runs[s] for s in seeds] for runs in expanded]


def _split_against(against: str) -> Tuple[str, str, Optional[str]]:
    """``<run>:<grid>[/<family>]`` → ``(run, grid, family or None)``; ``<run>`` may be a ``run:`` reference."""
    from mars_rec.run_config import has_run_file_extension, is_run_spec

    run, grid_config = _split_unit(against)
    if grid_config is None:
        run, sep, grid_config = against.rpartition(":")
        if not sep or not run or (is_run_spec(against) and not has_run_file_extension(run.partition("?")[0])):
            raise click.BadParameter(f"{against!r}: expected '<run>:<grid>[/<family>]'", param_hint="--against")
    grid, _, family = grid_config.partition("/")
    if not grid:
        raise click.BadParameter(f"{against!r}: expected '<run>:<grid>[/<family>]'", param_hint="--against")
    return run, grid, family or None


def _grid_summary(run_dir: str, grid: str, required: bool = True):
    """``eval/<grid>/rerank/summary.csv`` of a run (``None`` when absent and not ``required``)."""
    import pandas as pd

    from mars_rec.utils.files import get_eval_dir

    path = os.path.join(get_eval_dir(run_dir, grid), "rerank", "summary.csv")
    if not os.path.exists(path):
        if not required:
            return None
        raise click.UsageError(
            f"{path} does not exist: run mars-rec evaluate --task-id {os.path.basename(run_dir)} "
            f"--reranker-grid <grid.toml> --name {grid}"
        )
    return pd.read_csv(path)


def _target_values(target: str, grid: str, metrics, splits=("val", "test")) -> dict:
    """``{split: (values, source)}`` of the target's ``metrics``, from the most comparable source.

    A grid configuration reads its grid's ``summary.csv``. A run reads, in order,
    the ``identity`` row of its own grid named ``grid`` (same protocol and query
    sample as the baseline grid), then ``eval/<split>`` (``metadata.json`` for
    test), then the kept epoch's ``val_<m>``.
    """
    import math

    from mars_rec.tradeoff import grid_value

    run, grid_config = _split_unit(target)
    run_dir = _run_dir(run)
    if grid_config is not None:
        own_grid, _, config = grid_config.partition("/")
        summary = _grid_summary(run_dir, own_grid)
        source = f"grid {own_grid!r}, configuration {config!r}"
        return {s: ({m: grid_value(summary, config, s, m) for m in metrics}, source) for s in splits}
    out = {}
    summary = _grid_summary(run_dir, grid, required=False)
    loaded = _load_run(run_dir) or {"best_metrics": {}, "val_eval": {}}
    for split in splits:
        if summary is not None and (summary["config"] == "identity").any():
            values = {m: grid_value(summary, "identity", split, m) for m in metrics}
            if all(v == v for v in values.values()):
                out[split] = (values, f"identity of its grid {grid!r} (same queries as the baseline grid)")
                continue
        if split == "test":
            values = {m: float(loaded["best_metrics"].get(m, math.nan)) for m in metrics}
            out[split] = (values, "eval/test (metadata.json)")
            continue
        values = {m: float(loaded["val_eval"].get(m, math.nan)) for m in metrics}
        if all(v == v for v in values.values()):
            out[split] = (values, "eval/val")
            continue
        values = {m: float(loaded["best_metrics"].get(f"val_{m}", math.nan)) for m in metrics}
        out[split] = (values, "the kept epoch (val_ranking_sample_size queries)")
    return out


def _compare_matched(
    target, against, match_spec, objective, select_on, metrics, eval_name, group_seeds,
    test_name, n_resamples, level, seed, by, holm, intersect, as_json,
):  # fmt: skip
    """``compare --target --against --match``: the baseline grid configuration matched to the target, tested."""
    import math

    import pandas as pd

    from mars_rec.stats import holm as holm_adjust
    from mars_rec.tradeoff import grid_value, matched_selection, parse_match, parse_objective

    try:
        clauses = parse_match(match_spec)
        obj = parse_objective(objective)
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    against_run, grid, family = _split_against(against)
    if group_seeds:
        targets, baselines = _seed_groups([target, against_run])
    else:
        targets, baselines = [target], [against_run]
    matched = list(dict.fromkeys(c.metric for c in clauses))

    per_family: dict = {}
    sources = set()
    for t, a in zip(targets, baselines):
        summary = _grid_summary(_run_dir(a), grid)
        values = _target_values(t, grid, matched)
        target_sel, source = values[select_on]
        sources.add(source)
        missing = [m for m, v in target_sel.items() if v != v]
        if missing:
            raise click.UsageError(f"target {t}: no {select_on} value for {missing} ({source})")
        try:
            chosen = matched_selection(summary, target_sel, clauses, obj, family, select_on)
        except ValueError as e:
            raise click.UsageError(f"{a}:{grid}: {e}") from e
        for record in chosen:
            entry = per_family.setdefault(record["family"], {"family": record["family"], "seeds": []})
            config = record["config"]
            entry["seeds"].append(
                {
                    "target": t,
                    "baseline": a,
                    "config": config,
                    "n_candidates": record["n_candidates"],
                    "n_feasible": record["n_feasible"],
                    "matched": {
                        m: {
                            **{f"target_{s}": values[s][0][m] for s in ("val", "test")},
                            **{
                                f"baseline_{s}": grid_value(summary, config, s, m) if config else math.nan
                                for s in ("val", "test")
                            },
                        }
                        for m in matched
                    },
                }
            )

    results, test_rows = [], []
    for fam, entry in per_family.items():
        seeds = entry["seeds"]
        feasible = all(s["config"] is not None for s in seeds)
        record = {"family": fam, "feasible": feasible, "configs": [s["config"] for s in seeds], "seeds": seeds}
        if feasible:
            aligned = [
                _align_per_query(
                    {
                        "baseline": _load_unit(f"{s['baseline']}:{grid}/{s['config']}", eval_name, "test"),
                        "target": _load_unit(s["target"], eval_name, "test"),
                    },
                    intersect,
                )
                for s in seeds
            ]
            rows = _paired_rows(aligned, [("baseline", "target")], metrics, test_name, n_resamples, level, seed, by)
            for row in rows:
                row["family"] = fam
            record["tests"] = rows
            test_rows.extend(rows)
        results.append(record)
    if holm and test_rows:
        for row, p in zip(test_rows, holm_adjust([r["p_value"] for r in test_rows])):
            row["p_holm"] = float(p)

    header = {
        "target": target,
        "against": against,
        "match": [str(c) for c in clauses],
        "objective": f"{obj[0]}:{obj[1]}",
        "select_on": select_on,
        "target_source": sorted(sources),
        "by": by,
        "n_seeds": len(targets),
    }
    if select_on == "val" and not all(src.startswith(("identity", "grid")) for src in sources):
        click.echo(
            "Warning: the target's validation values do not come from a reranker grid: they may use another "
            f"query sample than the baseline grid's validation. Run `mars-rec evaluate --reranker-grid ... "
            f"--name {grid}` on the target to match on the same queries.",
            err=True,
        )
    if as_json:
        click.echo(json.dumps({**header, "results": results}, indent=2, default=float))
        return

    click.echo(
        f"Target {target} vs baseline grid {against} ({len(targets)} seed(s)). Per family: best "
        f"{obj[0]} ({obj[1]}) on {select_on} among the configurations meeting {', '.join(map(str, clauses))}; "
        f"then paired by {by} on test. A = baseline, B = target, difference = B - A."
    )
    click.echo(f"Target {select_on} values from: {'; '.join(sorted(sources))}")
    if select_on == "test":
        click.echo("WARNING: matching on the test split; the reported test numbers are optimistic.")

    def mean(values):
        values = [v for v in values if v == v]
        return sum(values) / len(values) if values else math.nan

    lines = []
    for record in results:
        configs = ";".join(c or "—" for c in record["configs"])
        base = {"family": record["family"], "config": configs}
        for m in matched:
            for s in ("val", "test"):
                t_val = mean([x["matched"][m][f"target_{s}"] for x in record["seeds"]])
                b_val = mean([x["matched"][m][f"baseline_{s}"] for x in record["seeds"]])
                base[f"{m} {s} (A / B)"] = f"{_fmt(b_val)} / {_fmt(t_val)}"
        if not record["feasible"]:
            counts = ", ".join(f"{x['n_feasible']}/{x['n_candidates']}" for x in record["seeds"])
            lines.append({**base, "metric": "infeasible", "B - A": f"(feasible configurations per seed: {counts})"})
            continue
        pct = int(round(level * 100))
        for row in record["tests"]:
            lines.append(
                {
                    **base,
                    "metric": row["metric"],
                    "mean A": f"{row['mean_a']:.4f}",
                    "mean B": f"{row['mean_b']:.4f}",
                    "B - A": f"{row['difference']:+.4f}",
                    f"{pct}% CI": f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]",
                    "p": f"{row['p_value']:.4g}",
                    **({"p (Holm)": f"{row['p_holm']:.4g}"} if holm else {}),
                }
            )
    click.echo(pd.DataFrame(lines).fillna("").to_string(index=False))


def _split_unit(unit: str) -> Tuple[str, Optional[str]]:
    """``<run>[:<grid>/<config>]`` → ``(run, "<grid>/<config>" or None)``; ``<run>`` may be a ``run:`` reference.

    A reference's file path may hold ``:`` itself: the suffix is the part after the
    last ``:`` only when what precedes it (before any ``?query``) is a run file.
    """
    from mars_rec.run_config import has_run_file_extension, is_run_spec

    run, sep, grid_config = unit.rpartition(":")
    if not sep or "/" not in grid_config:
        return unit, None
    if is_run_spec(unit) and not has_run_file_extension(run.partition("?")[0]):
        return unit, None
    return run, grid_config


def _load_unit(unit: str, eval_name: str, grid_split: str):
    """Per-query metrics of a ``compare --units`` unit: ``<run>`` or ``<run>:<grid>/<config>``.

    ``<run>`` is a task id or a ``run:<file>[?param=value&...]`` reference.
    """
    run, grid_config = _split_unit(unit)
    if grid_config is not None:
        grid, _, config = grid_config.partition("/")
        if not grid or not config:
            raise click.BadParameter(f"unit {unit!r}: expected '<task_id>:<grid>/<config>'", param_hint="--units")
        return _load_per_query(run, grid, (grid_split, config))
    return _load_per_query(unit, eval_name)


def _pooled_values(aligned_by_seed, a, b, metric, by):
    """Paired values of ``a`` and ``b`` pooled over seed pairs, and the per-seed mean differences.

    In each seed pair the units are users (queries averaged per user) or queries;
    a unit's values are then averaged over the seeds that evaluate it, so the
    mean of ``b - a`` is the mean of its per-seed differences. With one seed this
    is the plain per-user (per-query) vector.
    """
    import pandas as pd

    from mars_rec.stats import per_user_means

    parts, per_seed = [], []
    for aligned in aligned_by_seed:
        index = aligned[a].index
        va = aligned[a][metric].to_numpy(dtype=float)
        vb = aligned[b][metric].to_numpy(dtype=float)
        if by == "user":
            users = index.get_level_values("user").to_numpy()
            keys, va = per_user_means(va, users)
            _, vb = per_user_means(vb, users)
            index = pd.Index(keys, name="user")
        per_seed.append(float(vb.mean() - va.mean()))
        parts.append(pd.DataFrame({"a": va, "b": vb}, index=index))
    frame = pd.concat(parts)
    if len(parts) > 1:
        frame = frame.groupby(level=list(range(frame.index.nlevels)), sort=True).mean()
    return frame["a"].to_numpy(), frame["b"].to_numpy(), per_seed


def _paired_rows(aligned_by_seed, pairs, metrics, test_name, n_resamples, level, seed, by) -> list:
    """One record per metric and ``(a, b)`` pair: the paired test on the values pooled over seeds."""
    from mars_rec.stats import PAIRED_TESTS

    reference = aligned_by_seed[0][pairs[0][0]]
    for metric in metrics:
        if metric not in reference.columns:
            available = [c for c in reference.columns if "@" in c]
            raise click.BadParameter(
                f"{metric!r} is not in per_query.parquet; available: {available}", param_hint="--metric"
            )
    test = PAIRED_TESTS[test_name]
    rows = []
    for metric in metrics:
        for a, b in pairs:
            va, vb, per_seed = _pooled_values(aligned_by_seed, a, b, metric, by)
            result = test(va, vb, n_resamples=n_resamples, level=level, seed=seed)
            row = {"metric": metric, "a": a, "b": b, **result.to_dict()}
            if len(aligned_by_seed) > 1:
                row.update(n_seeds=len(aligned_by_seed), per_seed_difference=per_seed)
            rows.append(row)
    return rows


def _compare_aligned(aligned_by_seed, ids, metrics, test_name, n_resamples, level, seed, by, holm, as_json):
    """The paired tests of ``compare`` on per-query frames aligned by :func:`_align_per_query`.

    ``aligned_by_seed`` holds one aligned mapping per seed pair; with several, each
    pair of units gets one test on the values pooled by :func:`_pooled_values`.
    """
    import itertools

    import pandas as pd

    from mars_rec.stats import holm as holm_adjust

    reference = aligned_by_seed[0][ids[0]]
    n_seeds = len(aligned_by_seed)
    n_queries = [len(aligned[ids[0]]) for aligned in aligned_by_seed]
    table = pd.DataFrame(
        _paired_rows(
            aligned_by_seed, list(itertools.combinations(ids, 2)), metrics, test_name, n_resamples, level, seed, by
        )
    )
    if holm:
        table["p_holm"] = holm_adjust(table["p_value"].to_numpy())

    if as_json:
        records = table.to_dict("records")
        out = {"by": by, "n_queries": n_queries[0] if n_seeds == 1 else n_queries, "results": records}
        if n_seeds > 1:
            out["n_seeds"] = n_seeds
        click.echo(json.dumps(out, indent=2))
        return
    users = reference.index.get_level_values("user").to_numpy()
    if n_seeds == 1:
        click.echo(
            f"{n_queries[0]} queries, {len(set(users))} users; paired by {by} "
            f"({test_name}, {n_resamples} resamples, seed {seed}); difference = B - A"
        )
    else:
        click.echo(
            f"{n_seeds} seed pairs ({', '.join(map(str, n_queries))} queries), pooled: values averaged per {by} "
            f"over the seeds, then paired by {by} ({test_name}, {n_resamples} resamples, seed {seed}); "
            "difference = B - A"
        )
    pct = int(round(level * 100))
    prefix = os.path.commonprefix(ids)  # task ids share "<TaskFamily>____<batch>____": show the hashes

    def short(task_id):
        return f"…{task_id[len(prefix) :]}" if len(prefix) > 3 else task_id

    shown = pd.DataFrame(
        {
            "metric": table["metric"],
            "A": table["a"].map(short),
            "B": table["b"].map(short),
            "mean A": table["mean_a"].map("{:.4f}".format),
            "mean B": table["mean_b"].map("{:.4f}".format),
            "B - A": table["difference"].map("{:+.4f}".format),
            "rel": table["relative_difference"].map(lambda v: "-" if pd.isna(v) else f"{v:+.1%}"),
            f"{pct}% CI": [f"[{lo:+.4f}, {hi:+.4f}]" for lo, hi in zip(table["ci_low"], table["ci_high"])],
            "p": table["p_value"].map("{:.4g}".format),
        }
    )
    if holm:
        shown["p (Holm)"] = table["p_holm"].map("{:.4g}".format)
    if n_seeds > 1:
        shown["per seed B - A"] = table["per_seed_difference"].map(lambda d: " ".join(f"{v:+.4f}" for v in d))
    click.echo(shown.to_string(index=False))


@cli.command("predict")
@click.option("--model-dir", required=False, default=None, help="Full path to the model task directory.")
@click.option(
    "--task-id",
    required=False,
    default=None,
    help="Task ID (looks up inside the standard results directory), or a run reference "
    "'run:<file>[?seed=N&...]' to a finished run.",
)
@click.option("--data", required=True, help="Path to input data file (parquet or CSV).")
@click.option("--output", default="result.json", help="Output file path.")
@click.option("--batch-size", default=128, type=int, help="Batch size for inference.")
@click.option("--top-k", default=10, type=int, help="Number of top items per user.")
@click.option("--device", default="cpu", help="Device for inference (cpu, cuda, cuda:0, ...).")
@click.option(
    "--legacy-top10s/--no-legacy-top10s",
    default=None,
    hidden=True,
    help="Removed in 0.3.0 (result.json has only `top_k`). --no-legacy-top10s is accepted and ignored.",
)
@_reranker_options
def predict(
    model_dir, task_id, data, output, batch_size, top_k, device, legacy_top10s, reranker, reranker_params, rerank_depth
):
    """Run inference on a trained model and produce top-k predictions."""
    import sys

    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    if legacy_top10s:
        raise click.UsageError("--legacy-top10s was removed in 0.3.0: result.json has only 'top_k' (same lists).")
    if model_dir is None and task_id is None:
        click.echo("Error: Provide either --model-dir or --task-id.", err=True)
        raise SystemExit(1)

    if model_dir is None:
        model_dir = _task_dir_arg(task_id)

    if not os.path.isdir(model_dir):
        click.echo(f"Error: Directory not found: {model_dir}", err=True)
        raise SystemExit(1)

    from mars_rec.inference import run_inference

    run_inference(
        task_dir=model_dir,
        data_path=data,
        output_path=output,
        batch_size=batch_size,
        k=top_k,
        device=device,
        reranker=reranker,
        reranker_params=reranker_params,
        rerank_depth=rerank_depth,
    )


@cli.command("export")
@click.option("--model-dir", required=False, default=None, help="Full path to the model task directory.")
@click.option(
    "--task-id",
    required=False,
    default=None,
    help="Task ID (looks up inside the standard results directory), or a run reference "
    "'run:<file>[?seed=N&...]' to a finished run.",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["pt2", "torchscript", "onnx"]),
    default="pt2",
    show_default=True,
    help="pt2 = torch.export (recommended); torchscript = torch.jit.trace; onnx needs onnx + onnxscript.",
)
@click.option("--output", default=None, help="Output directory (default: <task>/model/export/).")
@click.option(
    "--data",
    default=None,
    help="Raw example rows (parquet or CSV), pre-processed like predict. Required for array / sequence inputs.",
)
@click.option("--batch-size", default=8, type=int, help="Example rows to export and check with.")
@click.option("--device", default="cpu", help="Device to export on.")
def export(model_dir, task_id, fmt, output, data, batch_size, device):
    """Export a trained model (pt2 / TorchScript / ONNX) with an export.json manifest.

    The exported graph takes the indexed inputs of ``forward`` (dynamic batch
    dimension); it is reloaded and checked against the model before this
    command succeeds. See :mod:`mars_rec.export`.
    """
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    if model_dir is None and task_id is None:
        click.echo("Error: Provide either --model-dir or --task-id.", err=True)
        raise SystemExit(1)
    if model_dir is None:
        model_dir = _task_dir_arg(task_id)
    if not os.path.isdir(model_dir):
        click.echo(f"Error: Directory not found: {model_dir}", err=True)
        raise SystemExit(1)

    from mars_rec.export import ExportError, export_model

    try:
        manifest = export_model(
            model_dir, fmt=fmt, output_dir=output, data_path=data, batch_size=batch_size, device=device
        )
    except ExportError as e:
        click.echo(f"Error: {e}", err=True)
        raise SystemExit(1)
    target = output or os.path.join(model_dir, "model", "export")
    check = manifest["check"]
    click.echo(f"Exported {fmt}: {os.path.join(target, manifest['file'])}")
    click.echo(
        "Check: "
        + ("passed (max abs diff %.2g)" % check["max_abs_diff_example"] if check["checked"] else check["reason"])
    )
    click.echo(f"Manifest: {os.path.join(target, 'export.json')}")


def _parse_ks(value):
    """``"1,5,10"`` → ``[1, 5, 10]`` (``--ks``); ``None`` stays ``None``."""
    if value is None:
        return None
    try:
        ks = [int(v) for v in str(value).split(",") if v.strip()]
    except ValueError as exc:
        raise click.BadParameter(f"comma-separated positive integers, got {value!r}", param_hint="--ks") from exc
    if not ks or min(ks) < 1:
        raise click.BadParameter(f"comma-separated positive integers, got {value!r}", param_hint="--ks")
    return ks


def _evaluate_reranker_grid(
    model_dir,
    grid_path,
    *,
    data,
    reranker,
    output,
    split,
    eval_name,
    select_objective,
    constraint,
    rerank_depth,
    rerank_block_size,
    sample_size_eval,
    batch_size,
    device,
    prefilter,
    ks=None,
    exposure_k=None,
):
    """``mars-rec evaluate --reranker-grid``: run the grid and print its summary / selection."""
    import pandas as pd

    from mars_rec.simulation.training import run_rerank_grid

    try:
        if not os.path.isfile(grid_path):
            raise ValueError(f"Reranker grid file not found: {grid_path}")
        if data is not None:
            raise ValueError("--reranker-grid evaluates the run's own val / test splits: drop --data.")
        if reranker is not None:
            raise ValueError("--reranker-grid and --reranker are exclusive: put the reranker in the grid.")
        if output is not None:
            raise ValueError("--reranker-grid writes to <task_dir>/eval/<name>/rerank/: use --name, not --output.")
        if constraint and not select_objective:
            raise ValueError("--constraint needs --select (the objective the constraint bounds).")
        splits = ("val", "test") if split == "all" else (split,)
        result = run_rerank_grid(
            model_dir,
            grid_path,
            splits=splits,
            eval_name=eval_name or "rerank-grid",
            rerank_depth=rerank_depth,
            rerank_block_size=rerank_block_size,
            select=select_objective,
            constraint=constraint,
            sample_size_eval=sample_size_eval,
            batch_size=batch_size,
            device=device,
            enable_prefilter=prefilter,
            ks=ks,
            exposure_k=exposure_k,
        )
    except (ValueError, TypeError) as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)

    summary = result["summary"]
    evaluated = sorted({int(c.split("@")[1]) for c in summary.columns if c.startswith("ndcg@")}) or [10]
    k = exposure_k if exposure_k in evaluated else (10 if 10 in evaluated else evaluated[0])
    shown = [c for c in (f"ndcg@{k}", f"recall@{k}", f"coverage@{k}", f"gini@{k}") if c in summary.columns]
    shown += [c for c in summary.columns if c.startswith(("exposure", "group")) and c.endswith(f"@{k}")]
    click.echo("\n" + "=" * 60)
    click.echo(f"RERANKER GRID ({summary['config'].nunique()} configurations)")
    click.echo("=" * 60)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        click.echo(summary[["split", "config"] + shown].to_string(index=False, float_format="{:.4f}".format))
        if result["selection"] is not None:
            click.echo("\nSelected on validation" + (f" (subject to {constraint})" if constraint else "") + ":")
            click.echo(result["selection"].to_string(index=False, float_format="{:.4f}".format))
    click.echo(f"\nArtifacts: {result['output_dir']}")


@cli.command("evaluate")
@click.option("--model-dir", required=False, default=None, help="Full path to the model task directory.")
@click.option(
    "--task-id",
    required=False,
    default=None,
    help="Task ID (looks up inside the standard results directory), or a run reference "
    "'run:<file>[?seed=N&...]' to a finished run.",
)
@click.option(
    "--data",
    default=None,
    help="Path to external data file (CSV or parquet) for evaluation. Must contain the target column. If omitted, uses original training splits.",
)
@click.option(
    "--metric",
    multiple=True,
    help="Override validation metrics (e.g. --metric loss --metric f1_score --metric binary_accuracy). Uses original if omitted.",
)
@click.option(
    "--ranking-metrics/--no-ranking-metrics",
    default=None,
    help="Enable/disable ranking metrics (NDCG, HitRate, MRR, MAP).",
)
@click.option("--sample-size-eval", default=None, type=int, help="Override test-set sample size for evaluation.")
@click.option("--batch-size", default=None, type=int, help="Override batch size for evaluation.")
@click.option("--device", default=None, help="Override device (cpu, cuda, mps).")
@click.option(
    "--split",
    type=click.Choice(["val", "test", "all"]),
    default="all",
    help="Which split to evaluate: val, test, or all (default). Ignored when --data is provided.",
)
@click.option(
    "--output",
    default=None,
    help="Directory to save evaluation artifacts (metrics.json, predictions.csv, plots/). Defaults to <task_dir>/eval/<name>/.",
)
@click.option(
    "--name",
    "eval_name",
    default=None,
    help="Evaluation name, i.e. the <task_dir>/eval/<name>/ directory. Defaults to 'test' for the original splits and to the --data file name (without extension) for external data. Only 'test' refreshes metadata.json.",
)
@click.option(
    "--prefilter/--no-prefilter",
    default=False,
    help="Apply the project's CandidateProvider (eligibility filter) when generating ranking-metrics candidates. Default off: ranking metrics are computed against the legacy random-sample candidate pool. Configs without a provider declared are unaffected.",
)
@_reranker_options
@click.option(
    "--rerank-block-size",
    default=64,
    type=click.IntRange(min=1),
    show_default=True,
    help="Queries per block for batch rerankers.",
)
@click.option(
    "--reranker-grid",
    default=None,
    help="Run file (.toml/.yaml/.json) of reranker configurations to evaluate with one scoring pass per split "
    "(see docs/concepts/reranking.md). Written to <task_dir>/eval/<name or rerank-grid>/rerank/.",
)
@click.option(
    "--select",
    "select_objective",
    default=None,
    help="With --reranker-grid: per family, pick the configuration with the best '<metric>[:min|max]' on the "
    "validation split (e.g. 'ndcg@10:max') and report it on test.",
)
@click.option(
    "--constraint",
    default="",
    help="With --select: clauses the chosen configuration must satisfy on validation "
    "(e.g. 'exposure_tv@10<=0.05,coverage@10>=0.2').",
)
@click.option(
    "--ks",
    "ks",
    default=None,
    callback=lambda ctx, param, value: _parse_ks(value),
    help="Comma-separated ranking cut-offs for this evaluation (e.g. 1,5,10); default: the run's ranking_ks. "
    "No retraining.",
)
@click.option(
    "--exposure-k",
    type=int,
    default=None,
    help="Exposure cut-off given to rerankers (RerankContext.exposure_k); one of the cut-offs. "
    "Default: the run's ranking_exposure_k, else the smallest k >= 10.",
)
def evaluate_cmd(
    model_dir,
    task_id,
    data,
    metric,
    ranking_metrics,
    sample_size_eval,
    batch_size,
    device,
    split,
    output,
    eval_name,
    prefilter,
    reranker,
    reranker_params,
    rerank_depth,
    rerank_block_size,
    reranker_grid,
    select_objective,
    constraint,
    ks,
    exposure_k,
):
    """Re-run evaluation on training splits or on a new external dataset.

    \b
    Flow 1 (original data):
      mars-rec evaluate --task-id <ID> --ranking-metrics --metric f1_score

    \b
    Flow 2 (external data, written to <task_dir>/eval/new_test/):
      mars-rec evaluate --task-id <ID> --data new_test.parquet --ranking-metrics

    \b
    Re-ranked (written to <task_dir>/eval/rerank-MMRReranker/; metadata.json untouched):
      mars-rec evaluate --task-id <ID> --reranker mars_rec.reranking.MMRReranker \\
        --reranker-params '{"similarity_column": "genre", "lambda_": 0.7}'

    \b
    Reranker grid, chosen on validation under a constraint (eval/rerank-grid/rerank/):
      mars-rec evaluate --task-id <ID> --reranker-grid grid.toml \\
        --select 'ndcg@10:max' --constraint 'exposure_tv@10<=0.05'

    \b
    Other cut-offs, e.g. the top slot of a slate (no retraining):
      mars-rec evaluate --task-id <ID> --ks 1,5,10 --exposure-k 1 --reranker-grid grid.toml \\
        --select 'hit_rate@1:max' --constraint 'exposure_tv@1<=0.1'
    """
    import sys

    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    if model_dir is None and task_id is None:
        click.echo("Error: Provide either --model-dir or --task-id.", err=True)
        raise SystemExit(1)

    if model_dir is None:
        model_dir = _task_dir_arg(task_id)

    if not os.path.isdir(model_dir):
        click.echo(f"Error: Directory not found: {model_dir}", err=True)
        raise SystemExit(1)

    if data is not None and not os.path.isfile(data):
        click.echo(f"Error: Data file not found: {data}", err=True)
        raise SystemExit(1)

    if reranker_grid is not None:
        _evaluate_reranker_grid(
            model_dir,
            reranker_grid,
            data=data,
            reranker=reranker,
            output=output,
            split=split,
            eval_name=eval_name,
            select_objective=select_objective,
            constraint=constraint,
            rerank_depth=rerank_depth,
            rerank_block_size=rerank_block_size,
            sample_size_eval=sample_size_eval,
            batch_size=batch_size,
            device=device,
            prefilter=prefilter,
            ks=ks,
            exposure_k=exposure_k,
        )
        return
    if select_objective or constraint:
        click.echo("Error: --select / --constraint need --reranker-grid.", err=True)
        raise SystemExit(1)

    from mars_rec.simulation.training import run_evaluate

    metrics_list = list(metric) if metric else None

    try:
        from mars_rec.utils.files import DEFAULT_EVAL_NAME, validate_eval_name

        if eval_name is not None:
            validate_eval_name(eval_name)
        if data is not None and eval_name == DEFAULT_EVAL_NAME and output is None:
            raise ValueError(f"The evaluation name {DEFAULT_EVAL_NAME!r} is reserved for the original test split.")
        if reranker is not None and eval_name == DEFAULT_EVAL_NAME and output is None:
            raise ValueError(
                f"The evaluation name {DEFAULT_EVAL_NAME!r} holds the model's own metrics: pick another --name."
            )
        if reranker is not None and split == "val":
            raise ValueError("--reranker re-ranks the test queries: use --split test (or all).")
        if reranker_params and reranker is None:
            raise ValueError("--reranker-params needs --reranker.")
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)

    try:
        results = run_evaluate(
            task_dir=model_dir,
            metrics=metrics_list,
            ranking_metrics=ranking_metrics,
            sample_size_eval=sample_size_eval,
            batch_size=batch_size,
            device=device,
            eval_split=split,
            data_path=data,
            output_dir=output,
            enable_prefilter=prefilter,
            eval_name=eval_name,
            reranker=reranker,
            reranker_params=reranker_params,
            rerank_depth=rerank_depth,
            rerank_block_size=rerank_block_size,
            ks=ks,
            exposure_k=exposure_k,
        )
    except ValueError as exc:
        if "ranking_ks" not in str(exc) and "ranking_exposure_k" not in str(exc):
            raise
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)

    # Print summary
    click.echo("\n" + "=" * 60)
    click.echo("EVALUATION SUMMARY")
    click.echo("=" * 60)

    if "val_metrics" in results and results["val_metrics"]:
        click.echo("\nPoint-wise metrics:")
        for k, v in results["val_metrics"].items():
            click.echo(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")

    if results.get("ranking_metrics"):
        click.echo("\nRanking metrics:")
        for k, v in results["ranking_metrics"].items():
            click.echo(f"  {k}: {v:.6f}")

    if results.get("roc_auc_metrics"):
        click.echo("\nROC-AUC metrics:")
        for k, v in results["roc_auc_metrics"].items():
            click.echo(f"  {k}: {v:.6f}")


@cli.command("visualize")
@click.option("--model-dir", required=False, default=None, help="Full path to the model task directory.")
@click.option(
    "--task-id",
    required=False,
    default=None,
    help="Task ID (looks up inside the standard results directory), or a run reference "
    "'run:<file>[?seed=N&...]' to a finished run.",
)
@click.option(
    "--mode",
    type=click.Choice(["svg", "summary"]),
    default="svg",
    help="svg: writes architecture.svg (default).  summary: prints a text table.",
)
@click.option(
    "--output",
    "-o",
    default=None,
    help="Output .svg path (svg mode only). Defaults to <task_dir>/model/architecture.svg.",
)
@click.option(
    "--trace/--no-trace", default=True, help="Trace tensor shapes via a forward pass (slightly slower, more accurate)."
)
@click.option("--device", default="cpu", help="Device for model instantiation.")
def visualize(model_dir, task_id, mode, output, trace, device):
    """Generate the architecture diagram for a trained model.

    \b
    Modes:
      svg     — Hand-rolled SVG flow diagram with feature pills, role
                colors, and tensor shapes (default).  No external deps.
      summary — Enhanced text table with feature groups + layer list.
    """
    import sys

    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    if model_dir is None and task_id is None:
        click.echo("Error: Provide either --model-dir or --task-id.", err=True)
        raise SystemExit(1)

    if model_dir is None:
        model_dir = _task_dir_arg(task_id)

    if not os.path.isdir(model_dir):
        click.echo(f"Error: Directory not found: {model_dir}", err=True)
        raise SystemExit(1)

    from mars_rec.visualization import (
        generate_architecture_diagram,
        load_model_from_task,
        print_text_summary,
    )

    click.echo(f"Loading model from: {model_dir}")
    model, project_config, index_mapping, params = load_model_from_task(
        model_dir,
        device=device,
    )
    model_cls = params.get("recommender_module_class", "?").split(".")[-1]
    click.echo(f"Model: {model_cls} | Input columns: {len(project_config.input_columns)}")

    if mode == "summary":
        print_text_summary(model, project_config, params)
        return

    if output is None:
        from mars_rec.utils.files import get_architecture_path

        output = get_architecture_path(model_dir)

    inputs = None
    if trace:
        # Trace with real rows of the run's split when its dataset is here
        # (true array / metadata lengths); else a synthetic batch.
        from mars_rec.export import ExportError, example_inputs

        try:
            inputs, _ = example_inputs(model_dir, project_config, index_mapping, batch_size=2, device=device)
        except (ExportError, OSError, ValueError, KeyError):
            inputs = None

    rendered = generate_architecture_diagram(
        model,
        project_config,
        params,
        output,
        index_mapping=index_mapping,
        trace=trace,
        device=device,
        example_inputs=inputs,
    )
    click.echo(f"SVG diagram saved to: {rendered}" + ("  (with forward-pass shape trace)" if trace else ""))


if __name__ == "__main__":
    cli()
