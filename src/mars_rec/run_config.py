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
"""

from __future__ import annotations

import configparser
import difflib
import io
import json
import os
from typing import Any, Dict, Mapping, Optional, Type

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


def load_run_config(path: str, task_cls: Optional[Type[luigi.Task]] = None) -> Dict[str, Any]:
    """Read and validate a run file; the result can be passed as ``task_cls(**config)``.

    :param path: ``.toml``, ``.yaml`` / ``.yml`` or ``.json`` run file.
    :param task_cls: Task to validate against. Defaults to
        :class:`~mars_rec.simulation.training.SupervisedModelTraining`.
    :raises RunConfigError: see :func:`read_run_config` and :func:`validate_run_config`.
    """
    if task_cls is None:
        from mars_rec.simulation.training import SupervisedModelTraining

        task_cls = SupervisedModelTraining
    return validate_run_config(read_run_config(path), task_cls, source=path)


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
