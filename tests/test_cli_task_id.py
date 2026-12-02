"""``mars-rec task-id``: the task id a ``run supervised`` would get, without running it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import luigi
import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.utils import files

ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_RUN = str(ROOT / "examples" / "synthetic" / "run.toml")


class IdTask(luigi.Task):
    project = luigi.Parameter()
    epochs = luigi.IntParameter(default=10)
    seed = luigi.IntParameter(default=42)
    ranking_metrics = luigi.BoolParameter(default=False)
    extra = luigi.DictParameter(default={})


@pytest.fixture
def restore_luigi_config():
    parser_cls = type(luigi.configuration.get_config())
    paths = list(parser_cls._config_paths)
    yield
    parser_cls._config_paths[:] = paths
    parser_cls._instance = None


def _task_id(*args):
    result = CliRunner().invoke(cli_mod.cli, ["task-id", "--task-class", f"{__name__}.IdTask", *args])
    assert result.exit_code == 0, result.output
    return result.output.strip()


class TestTaskIdCommand:
    def test_flags(self):
        expected = IdTask(project="p", epochs=3, ranking_metrics=True).task_id
        assert _task_id("--project", "p", "--epochs", "3", "--ranking-metrics") == expected

    def test_config_seed_and_override(self, tmp_path, restore_luigi_config):
        run = tmp_path / "run.toml"
        run.write_text('project = "p"\nepochs = 5\n[extra]\nn = 4\n')
        assert _task_id("--config", str(run)) == IdTask(project="p", epochs=5, extra={"n": 4}).task_id
        # --seed and a flag overriding the file
        assert (
            _task_id("--config", str(run), "--seed", "7", "--epochs", "2")
            == IdTask(project="p", epochs=2, seed=7, extra={"n": 4}).task_id
        )

    def test_config_does_not_leak_into_later_tasks(self, tmp_path, restore_luigi_config):
        run = tmp_path / "run.toml"
        run.write_text('project = "p"\nepochs = 5\n')
        _task_id("--config", str(run))
        assert IdTask(project="p").epochs == 10

    def test_json_reports_task_dir_and_completion(self, tmp_path, monkeypatch):
        monkeypatch.setattr(files, "OUTPUT_PATH", str(tmp_path))
        from mars_rec.simulation.training import SupervisedModelTraining

        params = {"project": "examples.synthetic.config.synthetic", "recommender_module_class": "m.M", "epochs": 2}
        args = ["task-id", "--json"] + [x for k, v in params.items() for x in (f"--{k.replace('_', '-')}", str(v))]
        out = json.loads(CliRunner().invoke(cli_mod.cli, args).output)
        task = SupervisedModelTraining(**params)
        assert out["task_id"] == task.task_id
        assert out["task_dir"] == files.get_task_dir(SupervisedModelTraining, task.task_id)
        assert out["complete"] is False and not os.path.exists(out["task_dir"])  # nothing created

        os.makedirs(out["task_dir"])
        Path(out["task_dir"], "_SUCCESS").touch()
        assert json.loads(CliRunner().invoke(cli_mod.cli, args).output)["complete"] is True

    def test_unknown_flag_is_a_usage_error(self):
        result = CliRunner().invoke(cli_mod.cli, ["task-id", "--task-class", f"{__name__}.IdTask", "--bogus", "1"])
        assert result.exit_code == 2
        assert "unrecognized arguments: --bogus 1" in result.output

    def test_missing_required_parameter_is_a_usage_error(self):
        result = CliRunner().invoke(cli_mod.cli, ["task-id", "--task-class", f"{__name__}.IdTask"])
        assert result.exit_code == 2
        assert "'project'" in result.output

    def test_does_not_run_luigi(self, monkeypatch):
        monkeypatch.setattr(cli_mod, "_run_luigi", lambda *a, **k: pytest.fail("task-id must not dispatch Luigi"))
        _task_id("--project", "p")


def test_invalidate_cache_builds_the_same_task(monkeypatch):
    """``--no-cache`` deletes the outputs of the task Luigi runs: same parser, same id."""
    built = []
    monkeypatch.setattr(IdTask, "invalidate_cache", lambda self: built.append(self.task_id), raising=False)
    cli_mod._invalidate_supervised_cache(("--project", "p", "--ranking-metrics", "--epochs", "3"), __name__, "IdTask")
    assert built == [IdTask(project="p", epochs=3, ranking_metrics=True).task_id]


def test_task_id_matches_an_actual_run(tmp_path):
    """The printed id is the directory a real ``run supervised`` writes (synthetic example)."""
    env = {**os.environ, "OUTPUT_PATH": str(tmp_path), "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}"}
    # The run file sets epochs = 5: --epochs overrides it, --seed adds a parameter.
    flags = ["--config", SYNTHETIC_RUN, "--seed", "7", "--epochs", "1"]

    def cli(*args):
        proc = subprocess.run(
            [sys.executable, "-m", "mars_rec.cli", *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
        return proc.stdout

    before = json.loads(cli("task-id", "--json", *flags))
    assert before["complete"] is False
    cli("run", "supervised", *flags)
    after = json.loads(cli("task-id", "--json", *flags))

    results = tmp_path / "models" / "SupervisedModelTraining" / "results"
    assert [p.name for p in results.iterdir()] == [before["task_id"]]
    assert after["task_id"] == before["task_id"] and after["complete"] is True
    assert json.loads((results / before["task_id"] / "params.json").read_text())["seed"] == 7


def test_json_output_is_parseable_with_run_references(tmp_path):
    """Logs go to stderr: resolving a ``${run:}`` reference loads Luigi's config, which logs (#86)."""
    model = '\nrecommender_module_class = "examples.synthetic.model.SyntheticMF"\n'
    (tmp_path / "base.toml").write_text('project = "examples.synthetic.config.synthetic"' + model)
    (tmp_path / "dep.toml").write_text(
        'project = "examples.synthetic.config.synthetic"'
        + model
        + '[recommender_extra_params]\nbase_task_dir = "${run:base.toml}"\n'
    )
    env = {**os.environ, "OUTPUT_PATH": str(tmp_path), "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}"}
    proc = subprocess.run(
        [sys.executable, "-m", "mars_rec.cli", "task-id", "--config", str(tmp_path / "dep.toml"), "--json"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    out = json.loads(proc.stdout)  # nothing but the JSON on stdout
    assert out["run_references"]["base"]["complete"] is False
    assert " : INFO : " in proc.stderr  # the log lines still reach the terminal


def test_logging_defaults_to_stderr():
    import logging

    from mars_rec.utils.logging import setup_logging

    root = logging.getLogger()
    saved = list(root.handlers)
    try:
        setup_logging(force=True)
        (handler,) = root.handlers
        assert handler.stream is sys.stderr
        setup_logging(force=True, stream=sys.stdout)
        assert root.handlers[0].stream is sys.stdout
    finally:
        for h in list(root.handlers):
            root.removeHandler(h)
        for h in saved:
            root.addHandler(h)
