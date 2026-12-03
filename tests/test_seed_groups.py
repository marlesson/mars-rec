"""The seed-aggregation key: runs with ``${run:}`` references and runs predating a parameter (issue #90)."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.run_config import configuration_key, load_run_config
from tests.test_results_tradeoff import GRID, _write_grid, _write_run


def _ref(seed, task_id, pinned=None, nested=None):
    params = {"project": "proj.fair", "recommender_module_class": "models.BPR", "epochs": "5", "seed": str(seed)}
    if nested:
        params["run_references"] = json.dumps(nested)
    ref = {"task_family": "SupervisedModelTraining", "task_id": task_id, "params": params}
    if pinned is not None:
        ref["pinned"] = pinned
    return ref


def _params(seed, refs=None, **extra):
    p = {"project": "proj.fair", "recommender_module_class": "models.PFA", "seed": seed, **extra}
    if refs is not None:
        p["run_references"] = refs
    return p


class TestConfigurationKey:
    def test_propagated_reference_seed_is_not_part_of_the_key(self):
        keys = {configuration_key(_params(s, {"bpr": _ref(s, f"BPR_{s}")})) for s in (42, 7, 13)}
        assert len(keys) == 1

    def test_pinned_seed_is_part_of_the_key(self):
        pinned42 = {configuration_key(_params(s, {"bpr": _ref(42, "BPR_42", pinned=["seed"])})) for s in (42, 7)}
        pinned7 = configuration_key(_params(42, {"bpr": _ref(7, "BPR_7", pinned=["seed"])}))
        assert len(pinned42) == 1 and pinned7 not in pinned42
        # and it differs from the unpinned configuration
        assert configuration_key(_params(7, {"bpr": _ref(7, "BPR_7")})) not in pinned42 | {pinned7}

    def test_legacy_record_without_pinned_field(self):
        """Recorded before ``pinned`` existed: a seed different from the run's seed was pinned."""
        a = configuration_key(_params(7, {"bpr": _ref(42, "BPR_42")}))
        b = configuration_key(_params(13, {"bpr": _ref(42, "BPR_42")}))
        assert a == b != configuration_key(_params(7, {"bpr": _ref(7, "BPR_7")}))

    def test_other_reference_parameters_stay_in_the_key(self):
        a = configuration_key(_params(1, {"bpr": _ref(1, "X")}))
        ref = _ref(1, "Y")
        ref["params"]["epochs"] = "10"
        assert configuration_key(_params(1, {"bpr": ref})) != a

    def test_nested_references(self):
        def run(s):
            inner = {"base": _ref(s, f"B_{s}")}
            return _params(s, {"mid": _ref(s, f"M_{s}", nested=inner)})

        assert configuration_key(run(1)) == configuration_key(run(2))

    def test_missing_and_default_id_neutral_parameters_match(self):
        old = _params(1)  # trained before run_references / monitor_constraint existed
        new = _params(2, refs={}, monitor_constraint="")
        assert configuration_key(old) == configuration_key(new)
        assert configuration_key(_params(1, monitor_constraint="val_x<=1")) != configuration_key(old)

    def test_seed_is_ignored_and_other_parameters_are_not(self):
        assert configuration_key(_params(1)) == configuration_key(_params(2))
        assert configuration_key(_params(1, learning_rate=0.1)) != configuration_key(_params(1, learning_rate=0.2))


class TestPinnedRecord:
    BASE = 'project = "examples.synthetic.config.synthetic"\nrecommender_module_class = "examples.synthetic.model.SyntheticMF"\n'

    def _dep(self, tmp_path, target):
        (tmp_path / "base.toml").write_text(self.BASE)
        (tmp_path / "dep.toml").write_text(self.BASE + f'[recommender_extra_params]\nb = "${{run:{target}}}"\n')
        return load_run_config(str(tmp_path / "dep.toml"), seed=3)["run_references"]["base"]

    def test_unpinned_reference_has_no_pinned_field(self, tmp_path):
        assert "pinned" not in self._dep(tmp_path, "base.toml")  # same record, same task id as before

    def test_pinned_reference_records_the_pins(self, tmp_path):
        assert self._dep(tmp_path, "base.toml?seed=42&epochs=2")["pinned"] == ["epochs", "seed"]


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path / "results"
    root.mkdir()
    monkeypatch.setattr(cli_mod, "_get_results_dir", lambda: str(root))
    return root


def _write(root, task_id, seed, val, test, refs=None, **extra):
    run_dir = _write_run(root, task_id, "models.PFA", {}, seed, val, test)
    params = json.loads((run_dir / "params.json").read_text())
    params.update(extra)
    if refs is not None:
        params["run_references"] = refs
    (run_dir / "params.json").write_text(json.dumps(params))
    return run_dir


def _results(*args):
    return CliRunner().invoke(cli_mod.cli, ["results", *args])


class TestResultsGroupSeeds:
    def test_seeds_with_references_merge(self, root):
        for i, s in enumerate((42, 7, 13)):
            _write(root, f"PFA{s}", s, (0.30 + i / 100, 0.05), (0.29, 0.05), refs={"bpr": _ref(s, f"BPR_{s}")})
        res = _results("--group-seeds", "--metric", "val_ndcg@10")
        assert res.exit_code == 0, res.output
        assert "Total: 1 configuration(s), 3 run(s)" in res.output, res.output
        assert "7,13,42" in res.output and "0.3100 ± 0.0100" in res.output

    def test_budget_and_rerank_grids_merge(self, root):
        for s in (42, 7, 13):
            run_dir = _write(root, f"PFA{s}", s, (0.30, 0.05), (0.29, 0.05), refs={"bpr": _ref(s, f"BPR_{s}")})
            _write_grid(run_dir, "rerank-grid", GRID)
        res = _results(
            "--budget", "exposure_tv@10<=0.05", "--include-rerank-grids", "--group-seeds", "--select-on", "val"
        )
        assert res.exit_code == 0, res.output
        assert "PFA13/rerank-grid/fair__strength=10 (+2)" in res.output, res.output  # 3 seeds of one configuration
        assert "0.2700 ± 0.0000 (exposure_tv@10 0.0300 ± 0.0000)" in res.output

    def test_pinned_bases_do_not_merge(self, root):
        _write(root, "P42a", 1, (0.3, 0.05), (0.3, 0.05), refs={"bpr": _ref(42, "BPR_42", pinned=["seed"])})
        _write(root, "P42b", 2, (0.3, 0.05), (0.3, 0.05), refs={"bpr": _ref(42, "BPR_42", pinned=["seed"])})
        _write(root, "P7", 1, (0.3, 0.05), (0.3, 0.05), refs={"bpr": _ref(7, "BPR_7", pinned=["seed"])})
        res = _results("--group-seeds", "--metric", "val_ndcg@10")
        assert res.exit_code == 0, res.output
        assert "Total: 2 configuration(s), 3 run(s)" in res.output, res.output  # pinned 42 (seeds 1,2) and pinned 7
        assert "1,2" in res.output

    def test_run_predating_run_references_merges(self, root):
        _write(root, "Old", 1, (0.30, 0.05), (0.29, 0.05))
        _write(root, "New", 2, (0.32, 0.05), (0.31, 0.05), refs={})
        res = _results("--group-seeds", "--metric", "val_ndcg@10")
        assert res.exit_code == 0, res.output
        assert "Total: 1 configuration(s), 2 run(s)" in res.output and "1,2" in res.output


def test_sweep_seed_means_group_by_configuration_label():
    """``sweep`` averages seeds per configuration label, which never contains the referenced run's id."""
    from mars_rec.sweep import SweepRun, rank_configurations

    runs = [
        SweepRun("base", {}, {"seed": s, "run_references": {"bpr": _ref(s, f"BPR_{s}")}}, seed=s, task_id=f"T{s}")
        for s in (42, 7, 13)
    ]
    metrics = {f"T{s}": {"val_loss": v} for s, v in ((42, 0.5), (7, 0.6), (13, 0.7))}
    ranking = rank_configurations(runs, metrics, "val_loss:min")
    assert len(ranking) == 1 and ranking[0]["n_seeds"] == 3
