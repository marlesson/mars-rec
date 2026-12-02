"""Run files referencing other runs: ``${run:base.toml}`` in ``recommender_extra_params``.

The reference is resolved per seed into a placeholder plus ``run_references``
(task family, id and significant parameters of the referenced run), the
referenced run becomes a Luigi dependency of the dependent run, and the model
receives the referenced run's directory under the current ``OUTPUT_PATH``.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.run_config import (
    RunConfigError,
    build_task,
    load_run_config,
    reference_tree,
    resolve_run_placeholders,
)
from mars_rec.simulation.training import SupervisedModelTraining
from mars_rec.utils import files

ROOT = Path(__file__).resolve().parent.parent

BASE = """
project = "examples.synthetic.config.synthetic"
recommender_module_class = "examples.synthetic.model.SyntheticMF"
loss_function = "bce_logits"
device = "cpu"
epochs = 2
[recommender_extra_params]
n_factors = 8
"""


def _dependent(target: str = "base.toml", epochs: int = 3) -> str:
    return f"""
project = "examples.synthetic.config.synthetic"
recommender_module_class = "examples.synthetic.model.SyntheticMF"
loss_function = "bce_logits"
device = "cpu"
epochs = {epochs}
[recommender_extra_params]
n_factors = 8
base_task_dir = "${{run:{target}}}"
"""


@pytest.fixture
def run_files(tmp_path):
    (tmp_path / "base.toml").write_text(BASE)
    (tmp_path / "dep.toml").write_text(_dependent())
    return tmp_path


@pytest.fixture
def restore_luigi_config():
    import luigi

    parser_cls = type(luigi.configuration.get_config())
    paths = list(parser_cls._config_paths)
    yield
    parser_cls._config_paths[:] = paths
    parser_cls._instance = None


def _task(config):
    return build_task(SupervisedModelTraining, config)


def _base_task(seed=None, **overrides):
    params = {
        "project": "examples.synthetic.config.synthetic",
        "recommender_module_class": "examples.synthetic.model.SyntheticMF",
        "loss_function": "bce_logits",
        "device": "cpu",
        "epochs": 2,
        "recommender_extra_params": {"n_factors": 8},
        **overrides,
    }
    if seed is not None:
        params["seed"] = seed
    return _task(params)


class TestResolution:
    def test_reference_becomes_placeholder_and_record(self, run_files):
        config = load_run_config(str(run_files / "dep.toml"))
        assert config["recommender_extra_params"]["base_task_dir"] == "run-ref://base"
        ref = config["run_references"]["base"]
        assert ref["task_family"] == "SupervisedModelTraining"
        assert ref["task_id"] == _base_task().task_id
        assert ref["params"]["epochs"] == "2"

    def test_seed_propagates_per_run(self, run_files):
        ids = {
            s: load_run_config(str(run_files / "dep.toml"), seed=s)["run_references"]["base"]["task_id"] for s in (1, 2)
        }
        assert ids[1] != ids[2]
        assert ids[1] == _base_task(seed=1).task_id and ids[2] == _base_task(seed=2).task_id
        # the dependent's own seed also propagates when no seed argument is given
        (run_files / "dep7.toml").write_text(_dependent().replace("epochs = 3", "epochs = 3\nseed = 7"))
        assert load_run_config(str(run_files / "dep7.toml"))["run_references"]["base"]["task_id"] == (
            _base_task(seed=7).task_id
        )

    def test_pinned_parameters(self, run_files):
        (run_files / "dep.toml").write_text(_dependent("base.toml?seed=5&epochs=4"))
        for seed in (1, 2):
            ref = load_run_config(str(run_files / "dep.toml"), seed=seed)["run_references"]["base"]
            assert ref["task_id"] == _base_task(seed=5, epochs=4).task_id

    def test_changing_the_base_changes_the_dependent_task_id(self, run_files):
        before = _task(load_run_config(str(run_files / "dep.toml"))).task_id
        (run_files / "base.toml").write_text(BASE.replace("epochs = 2", "epochs = 3"))
        after = _task(load_run_config(str(run_files / "dep.toml"))).task_id
        assert before != after

    def test_dependent_task_requires_the_base(self, run_files):
        task = _task(load_run_config(str(run_files / "dep.toml"), seed=3))
        (base,) = task.referenced_tasks()
        assert base.task_id == _base_task(seed=3).task_id
        assert base in task._requires()
        paths = [t.path for t in task.input()]
        assert paths == [t.path for t in task.requires().output()]  # input() is still the data preparation only

    def test_referenced_task_inherits_insignificant_params(self, run_files):
        config = load_run_config(str(run_files / "dep.toml"))
        assert _task({**config, "resume": True}).referenced_tasks()[0].resume is True
        assert _task(config).referenced_tasks()[0].resume is False

    def test_placeholder_follows_output_path(self, run_files, monkeypatch, tmp_path):
        task = _task(load_run_config(str(run_files / "dep.toml")))
        for root in (tmp_path / "a", tmp_path / "b"):
            monkeypatch.setattr(files, "OUTPUT_PATH", str(root))
            expected = files.get_task_dir(SupervisedModelTraining, task.referenced_tasks()[0].task_id)
            assert task.all_recommender_extra_params["base_task_dir"] == expected
            assert expected.startswith(str(root))

    def test_task_id_does_not_depend_on_output_path(self, run_files, monkeypatch, tmp_path):
        monkeypatch.setattr(files, "OUTPUT_PATH", str(tmp_path / "a"))
        a = _task(load_run_config(str(run_files / "dep.toml"))).task_id
        monkeypatch.setattr(files, "OUTPUT_PATH", str(tmp_path / "b"))
        assert _task(load_run_config(str(run_files / "dep.toml"))).task_id == a

    def test_without_references_the_task_id_is_unchanged(self, run_files):
        config = load_run_config(str(run_files / "base.toml"))
        assert "run_references" not in config
        assert "run_references" not in _task(config).to_str_params(only_significant=True)

    def test_nested_and_shared_references(self, run_files):
        (run_files / "mid.toml").write_text(_dependent("base.toml", epochs=4))
        (run_files / "top.toml").write_text(
            _dependent("mid.toml", epochs=5) + 'also_base = "${run:base.toml}"\nalso_base2 = "${run:./base.toml}"\n'
        )
        config = load_run_config(str(run_files / "top.toml"), seed=1)
        extra = config["recommender_extra_params"]
        assert extra["also_base"] == extra["also_base2"] == "run-ref://base"  # deduplicated
        assert set(config["run_references"]) == {"mid", "base"}
        lines = reference_tree(config["run_references"])
        assert lines[0].startswith("mid: ") and lines[1].startswith("  base: ")
        mid = [t for t in _task(config).referenced_tasks() if t.epochs == 4][0]
        assert mid.referenced_tasks()[0].task_id == _base_task(seed=1).task_id

    @pytest.mark.parametrize(
        "files_, match",
        [
            ({"dep.toml": _dependent("missing.toml")}, "not found"),
            ({"dep.toml": _dependent("dep.toml")}, "circular"),
            ({"dep.toml": _dependent("base.toml?nope=1")}, "unknown parameter 'nope'"),
            ({"dep.toml": _dependent("base.toml?epochs=x")}, "invalid pinned value"),
            ({"dep.toml": BASE + 'other = "prefix-${run:base.toml}"\n'}, "whole value"),
            ({"dep.toml": 'observation = "${run:base.toml}"\n' + BASE}, "only allowed in recommender_extra_params"),
        ],
    )
    def test_errors(self, run_files, files_, match):
        for name, text in files_.items():
            (run_files / name).write_text(text)
        with pytest.raises(RunConfigError, match=match):
            load_run_config(str(run_files / "dep.toml"))

    def test_mutual_cycle(self, run_files):
        (run_files / "a.toml").write_text(_dependent("b.toml"))
        (run_files / "b.toml").write_text(_dependent("a.toml"))
        with pytest.raises(RunConfigError, match=r"circular run reference \(a.toml -> b.toml -> a.toml\)"):
            load_run_config(str(run_files / "a.toml"))

    def test_stale_reference_is_detected(self, run_files):
        config = load_run_config(str(run_files / "dep.toml"))
        base = dict(config["run_references"]["base"], task_id="SupervisedModelTraining_x_0000000000")
        config = {**config, "run_references": {"base": base}}
        with pytest.raises(ValueError, match="rebuilds as"):
            _task(config).referenced_tasks()

    def test_unknown_placeholder(self):
        with pytest.raises(KeyError, match="nope"):
            resolve_run_placeholders({"a": "run-ref://nope"}, {})


class TestCli:
    def test_task_id_json_lists_references(self, run_files, restore_luigi_config):
        args = ["task-id", "--config", str(run_files / "dep.toml"), "--seed", "4", "--json"]
        result = CliRunner().invoke(cli_mod.cli, args)
        assert result.exit_code == 0, result.output
        out = json.loads(result.output)
        assert out["run_references"]["base"]["task_id"] == _base_task(seed=4).task_id
        assert out["run_references"]["base"]["complete"] is False

    def test_sweep_dry_run_lists_references(self, run_files):
        (run_files / "grid.toml").write_text("epochs = [3, 4]\n")
        args = ["sweep", "--config", str(run_files / "dep.toml"), "--grid", str(run_files / "grid.toml")]
        result = CliRunner().invoke(cli_mod.cli, [*args, "--seeds", "1,2", "--dry-run"])
        assert result.exit_code == 0, result.output
        required = {
            line.split("requires base: ")[1].split()[0]
            for line in result.output.splitlines()
            if "requires base" in line
        }
        assert required == {_base_task(seed=1).task_id, _base_task(seed=2).task_id}


MODEL = """
import os

from examples.synthetic.model import SyntheticMF


class DependentMF(SyntheticMF):
    def __init__(self, project_config, index_mapping, n_factors=8, base_task_dir=None):
        super().__init__(project_config, index_mapping, n_factors=n_factors)
        assert os.path.exists(os.path.join(base_task_dir, "_SUCCESS")), base_task_dir
        with open(os.path.join(os.environ["OUTPUT_PATH"], "seen.txt"), "a") as f:
            f.write(base_task_dir + "\\n")
"""


def test_seeds_train_each_base_once(tmp_path):
    """``run supervised --config dep.toml --seeds 1,2``: two bases, each trained once, then reused."""
    (tmp_path / "refmodel.py").write_text(MODEL)
    (tmp_path / "base.toml").write_text(BASE.replace("epochs = 2", "epochs = 1"))
    dep = _dependent(epochs=1).replace("examples.synthetic.model.SyntheticMF", "refmodel.DependentMF")
    (tmp_path / "dep.toml").write_text(dep)
    out = tmp_path / "out"
    env = {
        **os.environ,
        "OUTPUT_PATH": str(out),
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT), str(tmp_path)]),
    }

    def run():
        cmd = [sys.executable, "-m", "mars_rec.cli", "run", "supervised", "--config", str(tmp_path / "dep.toml")]
        proc = subprocess.run(
            [*cmd, "--seeds", "1,2"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]

    run()
    runs = glob.glob(str(out / "models" / "SupervisedModelTraining" / "results" / "*" / "_SUCCESS"))
    assert len(runs) == 4  # 2 bases + 2 dependents
    seen = (out / "seen.txt").read_text().split()
    assert len(set(seen)) == 2  # each dependent got its own seed's base
    mtimes = {p: os.path.getmtime(p) for p in runs}
    run()  # everything is complete: nothing is retrained
    assert {p: os.path.getmtime(p) for p in runs} == mtimes
