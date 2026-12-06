"""Run configuration files: training parameters in TOML, YAML or JSON.

A run file holds the parameters of a training task as a flat mapping, so an
experiment can be versioned and re-run instead of retyped as shell flags::

    # run.toml
    project = "examples.movielens100k_slate.config.movielens100k_slate"
    recommender_module_class = "examples.movielens100k_slate.model.ML100KSlateRanker"
    loss_function = "bce_logits"
    epochs = 8
    ranking_metrics = true

    [recommender_extra_params]
    n_factors = 32
    hidden_size = 64

Keys are the task's parameter names (``learning_rate`` or ``learning-rate``).
Tables / mappings become ``DictParameter`` values and arrays ``ListParameter``
values. Unknown keys and values a parameter cannot parse are rejected here,
with the parameter name, instead of being silently ignored by Luigi.

- CLI: ``mars-rec run supervised --config run.toml [--epochs 20 ...]``.
  The file becomes the task's section of the Luigi configuration, so flags
  given on the command line override it.
- Python: ``SupervisedModelTraining(**load_run_config("run.toml"))``.

The parameters end up in ``params.json`` and in the task id exactly as if
they had been passed as flags. ``.yaml`` / ``.yml`` files need PyYAML.

**References to other runs.** A value of ``recommender_extra_params`` can be
``"${run:other.toml}"`` (path relative to the referencing file): the run that
file defines, with **this run's seed** unless pinned (``"${run:other.toml?seed=42}"``;
any parameter can be pinned the same way). :func:`resolve_run_references` records
the referenced run in the ``run_references`` parameter (its task id and
significant parameters, so the dependent's task id changes when the referenced
run does) and leaves a placeholder that the model receives as the referenced
run's directory (:func:`resolve_run_placeholders`). The training requires the
referenced runs, so Luigi trains them first, or reuses them.
"""

from __future__ import annotations

import configparser
import difflib
import io
import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple, Type
from urllib.parse import parse_qsl

import luigi

SUPPORTED_SUFFIXES = (".toml", ".yaml", ".yml", ".json")


class RunConfigError(ValueError):
    """A run configuration file cannot be read or does not fit the task."""


def read_run_config(path: str) -> Dict[str, Any]:
    """Read a run file into a dict, without checking it against a task.

    :param path: ``.toml``, ``.yaml`` / ``.yml`` or ``.json`` file holding a mapping.
    :raises RunConfigError: unsupported suffix, unreadable file or not a mapping.
    """
    suffix = os.path.splitext(path)[1].lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise RunConfigError(
            f"{path}: unsupported run file type {suffix!r}; use one of {', '.join(SUPPORTED_SUFFIXES)}"
        )
    try:
        if suffix == ".toml":
            import tomllib

            with open(path, "rb") as f:
                data = tomllib.load(f)
        elif suffix == ".json":
            with open(path) as f:
                data = json.load(f)
        else:
            try:
                import yaml
            except ImportError as e:
                raise RunConfigError(
                    f"{path}: reading YAML needs PyYAML (pip install pyyaml), or use a .toml / .json run file"
                ) from e
            with open(path) as f:
                data = yaml.safe_load(f)
    except RunConfigError:
        raise
    except OSError as e:
        raise RunConfigError(f"{path}: {e.strerror or e}") from e
    except Exception as e:  # noqa: BLE001 — parser errors differ per format
        raise RunConfigError(f"{path}: cannot parse: {e}") from e
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise RunConfigError(f"{path}: the top level must be a mapping of parameter names, got {type(data).__name__}")
    return dict(data)


def _task_params(task_cls: Type[luigi.Task]) -> Dict[str, luigi.Parameter]:
    return dict(task_cls.get_params())


def validate_run_config(
    config: Mapping[str, Any], task_cls: Type[luigi.Task], source: str = "run config"
) -> Dict[str, Any]:
    """Check ``config`` against the parameters of ``task_cls`` and normalise it.

    Keys may use ``-`` or ``_``. Each value goes through the parameter's own
    normalisation and serialisation, so a value the CLI would reject is
    rejected here too.

    :param config: Parameter name → value, as read by :func:`read_run_config`.
    :param task_cls: The Luigi task the parameters are for.
    :param source: Name used in error messages (usually the file path).
    :returns: ``{param_name: normalised value}``.
    :raises RunConfigError: listing every unknown key (with suggestions) or the
        first value that does not parse.
    """
    params = _task_params(task_cls)
    normalised: Dict[str, Any] = {}
    unknown = []
    for key, value in config.items():
        name = str(key).replace("-", "_")
        if name not in params:
            unknown.append(str(key))
            continue
        param = params[name]
        try:
            normalised[name] = param.parse(param.serialize(param.normalize(value)))
        except Exception as e:  # noqa: BLE001 — every Parameter subclass raises its own error type
            raise RunConfigError(
                f"{source}: invalid value for {name!r} ({type(param).__name__}): {value!r} ({e})"
            ) from e
    if unknown:
        hints = []
        for key in unknown:
            close = difflib.get_close_matches(key.replace("-", "_"), params, n=1)
            hints.append(f"{key!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
        raise RunConfigError(f"{source}: unknown parameter(s) for {task_cls.__name__}: {', '.join(hints)}")
    return normalised


def load_run_config(
    path: str, task_cls: Optional[Type[luigi.Task]] = None, seed: Optional[int] = None, resolve: bool = True
) -> Dict[str, Any]:
    """Read and validate a run file; the result can be passed as ``task_cls(**config)``.

    :param path: ``.toml``, ``.yaml`` / ``.yml`` or ``.json`` run file.
    :param task_cls: Task to validate against. Defaults to
        :class:`~mars_rec.simulation.training.SupervisedModelTraining`.
    :param seed: The run's seed when it is given outside the file (``--seed`` / ``--seeds``):
        referenced runs (``${run:...}``) take it unless they pin their own.
    :param resolve: Resolve ``${run:...}`` references (:func:`resolve_run_references`).
        ``False`` keeps them as written (e.g. a sweep resolves them per run).
    :raises RunConfigError: see :func:`read_run_config`, :func:`validate_run_config` and
        :func:`resolve_run_references`.
    """
    if task_cls is None:
        from mars_rec.simulation.training import SupervisedModelTraining

        task_cls = SupervisedModelTraining
    raw = read_run_config(path)
    if resolve:
        raw = resolve_run_references(
            raw,
            task_cls,
            base_dir=os.path.dirname(os.path.abspath(path)),
            seed=seed,
            _stack=(os.path.realpath(path),),
        )
    return validate_run_config(raw, task_cls, source=path)


# ---------------------------------------------------------------------------
# References to other runs
# ---------------------------------------------------------------------------

#: Parameter holding the resolved references (``{key: {"task_family", "task_id", "params"}}``).
REFERENCES_PARAM = "run_references"
#: Parameters whose values may hold ``${run:...}`` references (the model's own parameters).
REFERENCE_PARAMS = ("recommender_extra_params",)

_REFERENCE = re.compile(r"^\$\{run:([^}?]+)(?:\?([^}]*))?\}$")
#: Stored form of a resolved reference (not ``${...}``: Luigi's config parser reads that as an
#: environment variable when the run file becomes the task's Luigi section).
PLACEHOLDER_PREFIX = "run-ref://"
_PLACEHOLDER = re.compile(r"^run-ref://(.+)$")


def _default(param: luigi.Parameter) -> Any:
    from luigi.parameter import _no_value

    return _no_value if param._default is _no_value else param._default


def build_task(task_cls: Type[luigi.Task], config: Mapping[str, Any], inherit_from: Optional[luigi.Task] = None):
    """``task_cls(**kwargs)`` with **every** parameter explicit: ``config``, else the class default.

    Luigi would otherwise read missing parameters from the task's section of the
    Luigi configuration, which ``run supervised --config`` fills with the
    *dependent* run's file: a referenced run would silently inherit it. Insignificant
    parameters (device, resume, ...) are taken from ``inherit_from`` when given.

    :raises RunConfigError: when a parameter without default is missing.
    """
    from luigi.parameter import _no_value

    kwargs: Dict[str, Any] = {}
    for name, param in task_cls.get_params():
        if name in config:
            kwargs[name] = config[name]
        elif not param.significant and inherit_from is not None:
            kwargs[name] = getattr(inherit_from, name)
        elif _default(param) is not _no_value:
            kwargs[name] = _default(param)
        else:
            raise RunConfigError(f"{task_cls.__name__}: parameter {name!r} has no value and no default")
    return task_cls(**kwargs)


def _default_seed(task_cls: Type[luigi.Task]) -> Optional[int]:
    params = _task_params(task_cls)
    return _default(params["seed"]) if "seed" in params else None


def resolve_run_references(
    config: Mapping[str, Any],
    task_cls: Type[luigi.Task],
    base_dir: str = ".",
    seed: Optional[int] = None,
    _stack: Tuple[str, ...] = (),
) -> Dict[str, Any]:
    """Replace the ``${run:<file>[?param=value&...]}`` values of ``config`` with placeholders.

    Each referenced file (relative to ``base_dir``) is read, its own references
    resolved recursively, pinned parameters applied and, unless pinned, ``seed`` set
    to this run's seed (``seed`` argument, else ``config["seed"]``, else the
    task's default). The referenced task is built with every parameter explicit
    (:func:`build_task`) and recorded under ``config["run_references"][key]``
    (task family, task id and significant parameters); the value becomes
    ``"run-ref://<key>"``, which :func:`resolve_run_placeholders` turns into the
    referenced run's directory. ``key`` is the referenced file's stem (made unique).

    :raises RunConfigError: a reference outside ``recommender_extra_params``, not the
        whole value, a missing file, a cycle, or an unknown pinned parameter.
    """
    params = _task_params(task_cls)
    if seed is None:
        seed = config.get("seed", _default_seed(task_cls))
    references: Dict[str, Any] = dict(config.get(REFERENCES_PARAM) or {})
    by_task: Dict[str, str] = {ref["task_id"]: key for key, ref in references.items()}

    def resolve_one(target: str, query: Optional[str], where: str) -> str:
        path = target if os.path.isabs(target) else os.path.join(base_dir, target)
        if not os.path.exists(path) and os.path.exists(target):
            path = target
        if not os.path.exists(path):
            raise RunConfigError(f"{where}: referenced run file {target!r} not found (relative to {base_dir})")
        real = os.path.realpath(path)
        if real in _stack:
            chain = " -> ".join(os.path.basename(p) for p in _stack + (real,))
            raise RunConfigError(f"{where}: circular run reference ({chain})")
        pins: Dict[str, Any] = {}
        for name, value in parse_qsl(query or "", keep_blank_values=True):
            name = name.replace("-", "_")
            if name not in params:
                raise RunConfigError(f"{where}: unknown parameter {name!r} pinned in {target!r}")
            try:
                pins[name] = params[name].parse(value)
            except Exception as e:  # noqa: BLE001 — each Parameter raises its own error
                raise RunConfigError(f"{where}: invalid pinned value {name}={value!r} ({e})") from e
        raw = {**read_run_config(path), **pins}
        if "seed" not in pins and seed is not None:
            raw["seed"] = seed
        resolved = resolve_run_references(
            raw, task_cls, base_dir=os.path.dirname(real), seed=raw.get("seed"), _stack=_stack + (real,)
        )
        task = build_task(task_cls, validate_run_config(resolved, task_cls, source=path))
        if task.task_id in by_task:
            return by_task[task.task_id]
        key = stem = os.path.splitext(os.path.basename(path))[0]
        n = 2
        while key in references:
            key, n = f"{stem}_{n}", n + 1
        references[key] = {
            "task_family": task.get_task_family(),
            "task_id": task.task_id,
            "params": task.to_str_params(only_significant=True),
        }
        if pins:  # only when pinned: an unpinned reference keeps the record (and the task id) it had
            references[key]["pinned"] = sorted(pins)
        by_task[task.task_id] = key
        return key

    def walk(value: Any, where: str, allowed: bool) -> Any:
        if isinstance(value, Mapping):
            return {k: walk(v, f"{where}.{k}", allowed) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [walk(v, f"{where}[{i}]", allowed) for i, v in enumerate(value)]
        if isinstance(value, str) and "${run:" in value:
            match = _REFERENCE.match(value.strip())
            if not match:
                raise RunConfigError(f"{where}: a run reference must be the whole value, got {value!r}")
            if not allowed:
                raise RunConfigError(
                    f"{where}: run references are only allowed in {', '.join(REFERENCE_PARAMS)} "
                    "(the model receives the referenced run's directory)"
                )
            return PLACEHOLDER_PREFIX + resolve_one(match.group(1).strip(), match.group(2), where)
        return value

    out = {k: walk(v, str(k), str(k).replace("-", "_") in REFERENCE_PARAMS) for k, v in config.items()}
    if references:
        out[REFERENCES_PARAM] = references
    return out


def _json_value(value: Any) -> Any:
    """``value`` as it reads back from ``params.json`` (tuples → lists, frozen dicts → dicts)."""
    return json.loads(json.dumps(value, default=lambda o: dict(o)))


def _neutral_defaults(task_cls: Optional[Type[luigi.Task]]) -> Dict[str, Any]:
    """``{name: default}`` of the task's parameters left out of the task id at their default."""
    if task_cls is None:
        from mars_rec.simulation.training import SupervisedModelTraining

        task_cls = SupervisedModelTraining
    declared = dict(task_cls.get_params())
    return {
        name: _json_value(_default(declared[name]))
        for name in getattr(task_cls, "_ID_NEUTRAL_AT_DEFAULT", ())
        if name in declared
    }


def _normalize_references(references: Any, run_seed: Any) -> Dict[str, Any]:
    """``run_references`` without what changes from one seed to the next of a configuration.

    Each reference keeps its family and significant parameters; the ``task_id`` goes,
    and so does the referenced run's ``seed`` when it followed this run's seed. A
    pinned seed (``?seed=``, recorded in ``pinned``) stays. References recorded before
    ``pinned`` existed count as pinned when their seed differs from this run's seed.
    """
    if isinstance(references, str):
        references = json.loads(references) if references.strip() else {}
    out: Dict[str, Any] = {}
    for key, ref in (references or {}).items():
        params = dict(ref.get("params") or {})
        ref_seed = params.get("seed")
        pinned = ref.get("pinned")
        seed_pinned = "seed" in pinned if pinned is not None else str(ref_seed) != str(run_seed)
        if not seed_pinned:
            params.pop("seed", None)
        if params.get(REFERENCES_PARAM):
            params[REFERENCES_PARAM] = _normalize_references(params[REFERENCES_PARAM], ref_seed)
        else:
            params.pop(REFERENCES_PARAM, None)
        out[key] = {"task_family": ref.get("task_family"), "params": params}
    return out


def configuration_key(params: Mapping[str, Any], task_cls: Optional[Type[luigi.Task]] = None) -> str:
    """The key under which seeds of one configuration are averaged (``results --group-seeds``).

    ``params`` (a run's ``params.json``) without ``seed``, normalised so that runs of the
    same configuration compare equal:

    - a parameter left out of the task id at its default (``_ID_NEUTRAL_AT_DEFAULT`` of
      ``task_cls``, default :class:`~mars_rec.simulation.training.SupervisedModelTraining`)
      is dropped when missing or at its default, so a run predating the parameter matches;
    - ``run_references`` keep each referenced run's family and parameters, without its
      task id and, unless pinned, without its seed (:func:`_normalize_references`).
    """
    p = dict(params)
    seed = p.pop("seed", None)
    for name, default in _neutral_defaults(task_cls).items():
        if name in p and _json_value(p[name]) == default:
            del p[name]
    if p.get(REFERENCES_PARAM):
        p[REFERENCES_PARAM] = _normalize_references(p[REFERENCES_PARAM], seed)
    else:
        p.pop(REFERENCES_PARAM, None)
    return json.dumps(p, sort_keys=True, default=str)


#: Prefix of a run reference given where a task id is expected (``mars-rec evaluate --task-id run:<file>``).
RUN_SPEC_PREFIX = "run:"
_RUN_FILE_EXTENSIONS = (".toml", ".yaml", ".yml", ".json")


def is_run_spec(value: Any) -> bool:
    """Whether ``value`` is a ``run:<file>[?param=value&...]`` reference (not a task id)."""
    return isinstance(value, str) and value.startswith(RUN_SPEC_PREFIX)


def split_run_spec(spec: str) -> Tuple[str, Optional[str]]:
    """``run:<file>[?query]`` → ``(file, query)``; the file is relative to the current directory."""
    if not is_run_spec(spec):
        raise RunConfigError(f"expected 'run:<file>[?param=value&...]', got {spec!r}")
    path, sep, query = spec[len(RUN_SPEC_PREFIX) :].partition("?")
    if not path:
        raise RunConfigError(f"{spec!r}: missing run file")
    return path, (query if sep else None)


def has_run_file_extension(path: str) -> bool:
    """Whether ``path`` names a run file (``.toml``, ``.yaml``, ``.yml`` or ``.json``)."""
    return path.lower().endswith(_RUN_FILE_EXTENSIONS)


def resolve_run_spec(spec: str, task_cls: Optional[Type[luigi.Task]] = None) -> luigi.Task:
    """The task a ``run:<file>[?param=value&...]`` reference names.

    Same resolution as a ``${run:...}`` value inside a run file: the file is read
    and validated (its own references resolved with the pinned seed), the
    query-string parameters are pinned over it, and the task is built with every
    parameter explicit (:func:`build_task`). So ``run:a.toml?seed=7`` has the
    task id of ``mars-rec run supervised --config a.toml --seed 7``.

    :param spec: The reference; the file is relative to the current directory.
    :param task_cls: Defaults to
        :class:`~mars_rec.simulation.training.SupervisedModelTraining`.
    :raises RunConfigError: a missing file, an unknown pinned parameter or an
        invalid value.
    """
    if task_cls is None:
        from mars_rec.simulation.training import SupervisedModelTraining

        task_cls = SupervisedModelTraining
    path, query = split_run_spec(spec)
    if not os.path.isfile(path):
        raise RunConfigError(f"{spec!r}: run file {path!r} not found (relative to {os.getcwd()})")
    params = _task_params(task_cls)
    pins: Dict[str, Any] = {}
    for name, value in parse_qsl(query or "", keep_blank_values=True):
        name = name.replace("-", "_")
        if name not in params:
            raise RunConfigError(f"{spec!r}: unknown parameter {name!r} pinned")
        try:
            pins[name] = params[name].parse(value)
        except Exception as e:  # noqa: BLE001 — each Parameter raises its own error
            raise RunConfigError(f"{spec!r}: invalid pinned value {name}={value!r} ({e})") from e
    raw = {**read_run_config(path), **pins}
    resolved = resolve_run_references(
        raw,
        task_cls,
        base_dir=os.path.dirname(os.path.abspath(path)),
        seed=raw.get("seed"),
        _stack=(os.path.realpath(path),),
    )
    return build_task(task_cls, validate_run_config(resolved, task_cls, source=path))


def referenced_task_dir(reference: Mapping[str, Any]) -> str:
    """Directory of a referenced run (``OUTPUT_PATH/models/<family>/results/<task_id>``)."""
    from mars_rec.utils import files

    return os.path.join(files.OUTPUT_PATH, "models", reference["task_family"], "results", reference["task_id"])


def resolve_run_placeholders(value: Any, references: Optional[Mapping[str, Any]]) -> Any:
    """``value`` with every ``"run-ref://<key>"`` replaced by the referenced run's directory.

    Applied to ``recommender_extra_params`` wherever a model is built (training,
    inference, export, visualization), so the directory follows ``OUTPUT_PATH``
    while the task id does not depend on it.

    :raises KeyError: for a placeholder whose key is not in ``references``.
    """
    if isinstance(value, Mapping):
        return {k: resolve_run_placeholders(v, references) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [resolve_run_placeholders(v, references) for v in value]
    if isinstance(value, str):
        match = _PLACEHOLDER.match(value)
        if match:
            key = match.group(1)
            if not references or key not in references:
                raise KeyError(f"run reference {key!r} is not in run_references")
            return referenced_task_dir(references[key])
    return value


def reference_tree(references: Optional[Mapping[str, Any]], indent: str = "") -> List[str]:
    """``["<key>: <task_id>", "  <nested key>: <task_id>", ...]``: the dependency tree of a run."""
    lines: List[str] = []
    for key, ref in (references or {}).items():
        lines.append(f"{indent}{key}: {ref['task_id']}")
        nested = ref.get("params", {}).get(REFERENCES_PARAM)
        if nested:
            lines.extend(reference_tree(json.loads(nested) if isinstance(nested, str) else nested, indent + "  "))
    return lines


def to_luigi_config(
    config: Mapping[str, Any], task_cls: Type[luigi.Task], base_config_path: Optional[str] = None
) -> str:
    """Render validated parameters as Luigi configuration text.

    The parameters go to the ``[<task family>]`` section, where Luigi reads
    parameter defaults; values given on the command line still win. The
    sections of ``base_config_path`` (the package's ``luigi.cfg``) are kept.

    :param config: Output of :func:`validate_run_config`.
    :param task_cls: The task whose section receives the parameters.
    :param base_config_path: Luigi configuration file to start from.
    """
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # keep parameter names as written
    if base_config_path and os.path.exists(base_config_path):
        parser.read(base_config_path)
    section = task_cls.get_task_family()
    if not parser.has_section(section):
        parser.add_section(section)
    params = _task_params(task_cls)
    for name, value in config.items():
        # Luigi's parser interpolates "%" (BasicInterpolation): escape it.
        parser.set(section, name, params[name].serialize(value).replace("%", "%%"))
    out = io.StringIO()
    parser.write(out)
    return out.getvalue()
