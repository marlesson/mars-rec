"""Tests for ``mars_rec.run_config`` and ``mars-rec run supervised --config``."""

from __future__ import annotations

import configparser
import json
import os
import subprocess

import luigi
import luigi.configuration
import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.run_config import (
    RunConfigError,
    load_run_config,
    read_run_config,
    to_luigi_config,
    validate_run_config,
)


class ConfigTask(luigi.Task):
    """Every parameter type a training task uses."""

    project = luigi.Parameter()
    epochs = luigi.IntParameter(default=10)
    learning_rate = luigi.FloatParameter(default=1e-3)
    ranking_metrics = luigi.BoolParameter(default=False)
    early_stop = luigi.BoolParameter(default=True)
    extra_params = luigi.DictParameter(default={})
    metrics = luigi.ListParameter(default=["loss"])
    mapping_path = luigi.OptionalParameter(default="x")
    device = luigi.ChoiceParameter(choices=["cpu", "cuda"], default="cpu")
    observation = luigi.Parameter(default="")


TOML = """
project = "pkg.config.project"
learning-rate = 0.01
ranking_metrics = true
early_stop = false
metrics = ["loss", "ndcg@10"]
observation = "lr 1% sweep"

[extra_params]
n_factors = 16
layers = [64, 32]
"""

EXPECTED = {
    "project": "pkg.config.project",
    "learning_rate": 0.01,
    "ranking_metrics": True,
    "early_stop": False,
    "metrics": ("loss", "ndcg@10"),
    "observation": "lr 1% sweep",
    "extra_params": {"n_factors": 16, "layers": (64, 32)},
}


@pytest.fixture
def toml_file(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(TOML)
    return str(path)


@pytest.fixture
def restore_luigi_config():
    paths = list(luigi.configuration.LuigiConfigParser._config_paths)
    yield
    luigi.configuration.LuigiConfigParser._config_paths[:] = paths
    luigi.configuration.LuigiConfigParser.reload()


def _plain(value):
    """FrozenOrderedDict / tuples → dict / tuples, for comparisons."""
    if isinstance(value, (dict, luigi.freezing.FrozenOrderedDict)):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_plain(v) for v in value)
    return value


# ---------------------------------------------------------------------------
# read_run_config
# ---------------------------------------------------------------------------


class TestReadRunConfig:
    def test_toml(self, toml_file):
        data = read_run_config(toml_file)
        assert data["learning-rate"] == 0.01 and data["extra_params"]["layers"] == [64, 32]

    def test_json_and_yaml_match_toml(self, tmp_path, toml_file):
        pytest.importorskip("yaml")
        import yaml

        data = read_run_config(toml_file)
        (tmp_path / "run.json").write_text(json.dumps(data))
        (tmp_path / "run.yaml").write_text(yaml.safe_dump(data))
        assert read_run_config(str(tmp_path / "run.json")) == data
        assert read_run_config(str(tmp_path / "run.yaml")) == data

    def test_empty_file_is_empty_config(self, tmp_path):
        (tmp_path / "run.yaml").write_text("")
        pytest.importorskip("yaml")
        assert read_run_config(str(tmp_path / "run.yaml")) == {}

    @pytest.mark.parametrize(
        "name, content, match",
        [
            ("run.ini", "a=1", "unsupported run file type '.ini'"),
            ("run.toml", "epochs = [1, ", "cannot parse"),
            ("run.json", "[1, 2]", "must be a mapping"),
            ("run.json", "{", "cannot parse"),
        ],
    )
    def test_rejects(self, tmp_path, name, content, match):
        (tmp_path / name).write_text(content)
        with pytest.raises(RunConfigError, match=match):
            read_run_config(str(tmp_path / name))

    def test_missing_file(self, tmp_path):
        with pytest.raises(RunConfigError, match="No such file"):
            read_run_config(str(tmp_path / "nope.toml"))


# ---------------------------------------------------------------------------
# validate_run_config / load_run_config
# ---------------------------------------------------------------------------


class TestValidateRunConfig:
    def test_normalises_names_and_values(self, toml_file):
        config = load_run_config(toml_file, ConfigTask)
        assert {k: _plain(v) for k, v in config.items()} == EXPECTED

    def test_unknown_keys_are_listed_with_suggestions(self):
        with pytest.raises(RunConfigError, match=r"'learnig_rate' \(did you mean 'learning_rate'\?\), 'zzz'"):
            validate_run_config({"project": "p", "learnig_rate": 1, "zzz": 2}, ConfigTask)

    @pytest.mark.parametrize(
        "key, value",
        [("epochs", "ten"), ("device", "tpu"), ("ranking_metrics", "maybe")],
    )
    def test_invalid_values_name_the_parameter(self, key, value):
        with pytest.raises(RunConfigError, match=rf"invalid value for '{key}'"):
            validate_run_config({key: value}, ConfigTask)

    def test_none_for_optional_parameter(self):
        assert validate_run_config({"mapping_path": None}, ConfigTask) == {"mapping_path": None}

    def test_result_builds_the_same_task_as_keyword_arguments(self, toml_file):
        config = load_run_config(toml_file, ConfigTask)
        direct = ConfigTask(
            project="pkg.config.project",
            learning_rate=0.01,
            ranking_metrics=True,
            early_stop=False,
            metrics=["loss", "ndcg@10"],
            observation="lr 1% sweep",
            extra_params={"n_factors": 16, "layers": [64, 32]},
        )
        assert ConfigTask(**config).task_id == direct.task_id

    def test_defaults_to_supervised_model_training(self, tmp_path):
        (tmp_path / "run.toml").write_text('epochs = 3\nloss_function = "bce_logits"\n')
        assert load_run_config(str(tmp_path / "run.toml")) == {"epochs": 3, "loss_function": "bce_logits"}


# ---------------------------------------------------------------------------
# to_luigi_config
# ---------------------------------------------------------------------------


class TestToLuigiConfig:
    def test_section_keeps_base_config_and_escapes_percent(self, toml_file, tmp_path):
        base = tmp_path / "base.cfg"
        base.write_text("[core]\nlog_level=WARNING\n")
        text = to_luigi_config(load_run_config(toml_file, ConfigTask), ConfigTask, str(base))

        parser = configparser.ConfigParser()  # BasicInterpolation, as Luigi
        parser.read_string(text)
        assert parser.get("core", "log_level") == "WARNING"
        assert parser.get("ConfigTask", "observation") == "lr 1% sweep"
        assert parser.get("ConfigTask", "early_stop") == "False"
        assert json.loads(parser.get("ConfigTask", "extra_params")) == {"n_factors": 16, "layers": [64, 32]}

    def test_luigi_reads_parameters_from_it(self, toml_file, tmp_path, restore_luigi_config):
        path = tmp_path / "luigi.cfg"
        path.write_text(to_luigi_config(load_run_config(toml_file, ConfigTask), ConfigTask))
        luigi.configuration.add_config_path(str(path))

        from_config = ConfigTask()
        assert {k: _plain(getattr(from_config, k)) for k in EXPECTED} == EXPECTED
        # Explicit values (command-line flags) still win.
        assert ConfigTask(epochs=3, learning_rate=0.5).learning_rate == 0.5


# ---------------------------------------------------------------------------
# mars-rec run supervised --config
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_luigi(monkeypatch):
    """Capture the dispatched command and the Luigi config file it receives."""
    calls = {}

    def fake_run(cmd, env):
        calls["cmd"] = cmd
        path = env.get("LUIGI_CONFIG_PATH")
        calls["config_path"] = path
        calls["config_text"] = open(path).read() if path and os.path.exists(path) else None
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(cli_mod.subprocess, "run", fake_run)
    return calls


class TestCliConfig:
    def test_config_becomes_task_section_and_flags_pass_through(self, toml_file, fake_luigi, restore_luigi_config):
        result = CliRunner().invoke(
            cli_mod.cli,
            ["run", "supervised", "--task-class", f"{__name__}.ConfigTask", "--config", toml_file, "--epochs", "3"],
        )
        assert result.exit_code == 0, result.output
        assert "Run config:" in result.output and "7 parameter(s)" in result.output
        assert fake_luigi["cmd"][4:] == [__name__, "ConfigTask", "--epochs", "3", "--local-scheduler"]

        parser = configparser.ConfigParser()
        parser.read_string(fake_luigi["config_text"])
        assert parser.get("ConfigTask", "learning_rate") == "0.01"
        assert parser.has_section("core")  # the package's luigi.cfg is kept
        assert not os.path.exists(fake_luigi["config_path"])  # temp file removed

    def test_invalid_config_fails_before_luigi(self, tmp_path, fake_luigi):
        bad = tmp_path / "bad.toml"
        bad.write_text("epoch = 3\n")
        result = CliRunner().invoke(
            cli_mod.cli, ["run", "supervised", "--task-class", f"{__name__}.ConfigTask", "--config", str(bad)]
        )
        assert result.exit_code == 2
        assert "did you mean 'epochs'" in result.output
        assert "cmd" not in fake_luigi

    def test_without_config_the_environment_is_untouched(self, fake_luigi, monkeypatch):
        monkeypatch.setenv("LUIGI_CONFIG_PATH", "/pkg/luigi.cfg")
        result = CliRunner().invoke(cli_mod.cli, ["run", "supervised", "--project", "p"])
        assert result.exit_code == 0, result.output
        assert fake_luigi["config_path"] == "/pkg/luigi.cfg"
        assert fake_luigi["cmd"][-3:] == ["--project", "p", "--local-scheduler"]


def test_synthetic_example_run_file_matches_run_training_py():
    """``examples/synthetic/run.toml`` and ``run_training.py`` must build the same task."""
    from mars_rec.simulation.training import SupervisedModelTraining

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    from_file = SupervisedModelTraining(**load_run_config(os.path.join(root, "examples", "synthetic", "run.toml")))
    from_script = SupervisedModelTraining(
        project="examples.synthetic.config.synthetic",
        recommender_module_class="examples.synthetic.model.SyntheticMF",
        recommender_extra_params={"n_factors": 16},
        epochs=5,
        batch_size=256,
        learning_rate=0.01,
        loss_function="bce_logits",
        negative_proportion=0.5,
        test_size=0.1,
        val_size=0.1,
        dataset_split_method="time",
        test_split_type="time",
        device="cpu",
        early_stopping_patience=2,
        metrics=["loss", "binary_accuracy"],
        ranking_metrics=True,
    )
    assert from_file.task_id == from_script.task_id
