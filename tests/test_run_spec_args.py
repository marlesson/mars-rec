"""``run:<file>[?param=value&...]`` references wherever a task id is accepted (issue #97)."""

from __future__ import annotations

import json
import os

import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.run_config import RunConfigError, resolve_run_spec, split_run_spec
from mars_rec.utils.files import get_eval_dir, get_eval_results_path

PROJECT = "tests._fixtures.rerank_project.rerank_project_config"

RUN = f"""
project = "{PROJECT}"
recommender_module_class = "mars_rec.model.base_model.LogisticRegression"
loss_function = "mse"
epochs = 2
batch_size = 8
metrics = ["loss"]
ranking_metrics = true
device = "cpu"
generator_workers = 0

[recommender_extra_params]
n_factors = 4
"""


@pytest.fixture
def restore_luigi_config():
    import luigi

    parser_cls = type(luigi.configuration.get_config())
    paths = list(parser_cls._config_paths)
    yield
    parser_cls._config_paths[:] = paths
    parser_cls._instance = None


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A run trained from ``configs/run.toml`` with seed 7, cwd and dataset dir in a temporary directory."""
    import luigi

    tmp = tmp_path_factory.mktemp("run_spec")
    (tmp / "configs").mkdir()
    (tmp / "configs" / "run.toml").write_text(RUN)
    mp = pytest.MonkeyPatch()
    mp.setenv("MARS_TEST_DATASET_DIR", str(tmp / "ds"))
    mp.chdir(tmp)
    luigi.task_register.Register.clear_instance_cache()
    task = resolve_run_spec("run:configs/run.toml?seed=7")
    task.requires().run()
    task.run()
    yield task
    mp.undo()


class TestResolution:
    def test_split(self):
        assert split_run_spec("run:a/b.toml?seed=7&epochs=3") == ("a/b.toml", "seed=7&epochs=3")
        assert split_run_spec("run:a.toml") == ("a.toml", None)
        with pytest.raises(RunConfigError):
            split_run_spec("abc")
        with pytest.raises(RunConfigError, match="missing run file"):
            split_run_spec("run:?seed=1")

    def test_same_task_id_as_task_id_command(self, tmp_path, monkeypatch, restore_luigi_config):
        (tmp_path / "run.toml").write_text(RUN)
        monkeypatch.chdir(tmp_path)
        for spec, flags in [
            ("run:run.toml", []),
            ("run:run.toml?seed=7", ["--seed", "7"]),
            ("run:run.toml?seed=7&epochs=3", ["--seed", "7", "--epochs", "3"]),
        ]:
            result = CliRunner().invoke(cli_mod.cli, ["task-id", "--config", "run.toml", *flags])
            assert result.exit_code == 0, result.output
            assert resolve_run_spec(spec).task_id == result.output.strip(), spec

    @pytest.mark.parametrize(
        "spec, match",
        [
            ("run:missing.toml", "not found"),
            ("run:run.toml?nope=1", "unknown parameter 'nope'"),
            ("run:run.toml?seed=x", "invalid pinned value seed"),
        ],
    )
    def test_errors(self, tmp_path, monkeypatch, spec, match):
        (tmp_path / "run.toml").write_text(RUN)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(RunConfigError, match=match):
            resolve_run_spec(spec)


class TestSplitUnit:
    @pytest.mark.parametrize(
        "unit, expected",
        [
            ("abc", ("abc", None)),
            ("abc:grid/mmr", ("abc", "grid/mmr")),
            ("run:a.toml", ("run:a.toml", None)),
            ("run:dir/a.toml", ("run:dir/a.toml", None)),
            ("run:a.toml?seed=7:grid/fair__lam=1e+03", ("run:a.toml?seed=7", "grid/fair__lam=1e+03")),
            ("run:C:/x/a.yaml", ("run:C:/x/a.yaml", None)),
            ("run:C:/x/a.yaml:g/c", ("run:C:/x/a.yaml", "g/c")),
        ],
    )
    def test_split_unit(self, unit, expected):
        assert cli_mod._split_unit(unit) == expected


class TestCommands:
    def test_unfinished_run_is_refused(self, tmp_path, monkeypatch):
        (tmp_path / "run.toml").write_text(RUN)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("mars_rec.utils.files.OUTPUT_PATH", str(tmp_path / "out"))
        result = CliRunner().invoke(cli_mod.cli, ["evaluate", "--task-id", "run:run.toml?seed=3"])
        assert result.exit_code != 0
        task_id = resolve_run_spec("run:run.toml?seed=3").task_id
        assert task_id in result.output and "has not finished" in result.output
        assert "mars-rec run supervised --config run.toml --seed 3" in result.output

    def test_evaluate_matches_task_id(self, trained):
        runner = CliRunner()
        by_id = runner.invoke(
            cli_mod.cli, ["evaluate", "--task-id", trained.task_id, "--ranking-metrics", "--name", "by_id"]
        )
        assert by_id.exit_code == 0, by_id.output
        by_ref = runner.invoke(
            cli_mod.cli,
            ["evaluate", "--task-id", "run:configs/run.toml?seed=7", "--ranking-metrics", "--name", "by_ref"],
        )
        assert by_ref.exit_code == 0, by_ref.output
        assert trained.task_id in by_ref.output

        def metrics(name):
            with open(get_eval_results_path(get_eval_dir(trained.task_dir, name))) as f:
                return json.load(f)

        assert metrics("by_ref") == metrics("by_id")

    def test_compare_accepts_references(self, trained):
        runner = CliRunner()
        assert os.path.isdir(get_eval_dir(trained.task_dir, "test"))
        # the same run twice: identical per-query metrics, a zero difference
        args = ["compare", "--metric", "ndcg@10", "--json", "--n-resamples", "50"]
        by_ref = runner.invoke(cli_mod.cli, [*args, "--task-ids", f"run:configs/run.toml?seed=7,{trained.task_id}"])
        assert by_ref.exit_code == 0, by_ref.output
        result = json.loads(by_ref.stdout[by_ref.stdout.index("{") :])["results"]
        assert result[0]["difference"] == 0.0 and result[0]["a"] == "run:configs/run.toml?seed=7"
        units = runner.invoke(cli_mod.cli, [*args, "--units", f"{trained.task_id},run:configs/run.toml?seed=7"])
        assert units.exit_code == 0, units.output

    @pytest.mark.parametrize("command", ["visualize", "export", "predict"])
    def test_other_commands_resolve_the_run_directory(self, trained, monkeypatch, command):
        seen = {}

        def fake(*args, **kwargs):
            seen["task_dir"] = kwargs.get("task_dir", args[0] if args else None)
            return {} if command != "export" else None

        target = {
            "visualize": "mars_rec.visualization.load_model_from_task",
            "export": "mars_rec.export.export_model",
            "predict": "mars_rec.inference.run_inference",
        }[command]
        monkeypatch.setattr(target, fake)
        args = [command, "--task-id", "run:configs/run.toml?seed=7"]
        if command == "predict":
            args += ["--data", "unused.csv"]
        CliRunner().invoke(cli_mod.cli, args)
        assert os.path.samefile(seen["task_dir"], trained.task_dir)
