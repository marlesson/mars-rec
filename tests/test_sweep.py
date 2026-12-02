"""``mars-rec sweep``: grid / one-at-a-time expansion, sequential runs, ranking on validation (issue #71)."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.sweep import (
    SweepRun,
    expand_sweep,
    flatten_grid,
    load_sweep,
    parse_objective,
    rank_configurations,
    run_sweep,
    set_dotted,
    sweep_id,
)

ROOT = Path(__file__).resolve().parent.parent
BASE = {"learning_rate": 0.01, "epochs": 2, "recommender_extra_params": {"n_factors": 16, "dropout": 0.1}}


# ---------------------------------------------------------------------------
# Expansion
# ---------------------------------------------------------------------------


class TestExpand:
    def test_flatten(self):
        assert flatten_grid({"lr": [1, 2], "recommender_extra_params": {"n_factors": [4]}, "epochs": 3}) == {
            "lr": [1, 2],
            "recommender_extra_params.n_factors": [4],
            "epochs": [3],
        }
        with pytest.raises(ValueError, match="empty list"):
            flatten_grid({"lr": []})

    def test_set_dotted_copies(self):
        out = set_dotted(BASE, "recommender_extra_params.n_factors", 4)
        assert out["recommender_extra_params"] == {"n_factors": 4, "dropout": 0.1}
        assert BASE["recommender_extra_params"]["n_factors"] == 16
        assert set_dotted({}, "a.b", 1) == {"a": {"b": 1}}

    def test_grid_is_the_cartesian_product(self):
        configs = expand_sweep(BASE, {"learning_rate": [0.01, 0.003], "recommender_extra_params.n_factors": [4, 16]})
        assert [label for label, _, _ in configs] == [
            "learning_rate=0.01,n_factors=4",
            "learning_rate=0.01,n_factors=16",
            "learning_rate=0.003,n_factors=4",
            "learning_rate=0.003,n_factors=16",
        ]
        _, overrides, config = configs[2]
        assert overrides == {"learning_rate": 0.003, "recommender_extra_params.n_factors": 4}
        assert config["recommender_extra_params"] == {"n_factors": 4, "dropout": 0.1} and config["epochs"] == 2

    def test_one_at_a_time(self):
        grid = {
            "learning_rate": [0.01, 0.003, 0.001],
            "recommender_extra_params": {"n_factors": [8, 16]},
            "batch_size": [64, 512],
        }
        configs = expand_sweep(BASE, grid, mode="one-at-a-time", defaults={"batch_size": 512})
        assert [label for label, _, _ in configs] == [
            "base",
            "learning_rate=0.003",
            "learning_rate=0.001",
            "n_factors=8",
            "batch_size=64",
        ]  # base values (0.01, 16, the default 512) are not repeated
        assert configs[0][2] == BASE
        assert configs[3][2]["learning_rate"] == 0.01 and configs[3][2]["recommender_extra_params"]["n_factors"] == 8

    def test_errors(self):
        with pytest.raises(ValueError, match="mode"):
            expand_sweep(BASE, {"a": [1]}, mode="random")
        with pytest.raises(ValueError, match="empty"):
            expand_sweep(BASE, {})
        with pytest.raises(ValueError, match="duplicate"):
            expand_sweep(BASE, {"learning_rate": [0.1, 0.1]})
        labels = [label for label, _, _ in expand_sweep(BASE, {"x.n": [1], "y.n": [2]})]
        assert labels == ["x.n=1,y.n=2"]  # shared short names keep the full key

    def test_sweep_id_is_deterministic(self):
        a = sweep_id("T", BASE, {"lr": [1, 2]}, "grid", [1])
        assert a == sweep_id("T", dict(BASE), {"lr": [1, 2]}, "grid", [1]) and a.startswith("sweep-")
        assert a != sweep_id("T", BASE, {"lr": [1, 2]}, "one-at-a-time", [1])


# ---------------------------------------------------------------------------
# Running and ranking
# ---------------------------------------------------------------------------


def _runs(*labels_seeds):
    return [SweepRun(label, {"p": label}, {}, seed=seed, task_id=f"{label}-{seed}") for label, seed in labels_seeds]


class TestRunAndRank:
    def test_stops_at_the_first_failure_unless_keep_going(self):
        runs = _runs(("a", 1), ("b", 1), ("c", 1), ("d", 1))
        trained = []
        train = lambda run: trained.append(run.label) or run.label != "b"  # noqa: E731
        run_sweep(runs, train, is_done=lambda run: run.label == "a")
        assert [r.status for r in runs] == ["reused", "failed", "skipped", "skipped"] and trained == ["b"]
        runs = _runs(("a", 1), ("b", 1), ("c", 1))
        run_sweep(runs, train, is_done=lambda run: False, keep_going=True)
        assert [r.status for r in runs] == ["trained", "failed", "trained"]

    def test_rank_by_validation_with_seeds_and_constraint(self):
        runs = _runs(("a", 1), ("a", 2), ("b", 1), ("b", 2), ("c", 1))
        metrics = {
            "a-1": {"val_ndcg@10": 0.30, "val_tv": 0.20},
            "a-2": {"val_ndcg@10": 0.32, "val_tv": 0.20},
            "b-1": {"val_ndcg@10": 0.25, "val_tv": 0.05},
            "b-2": {"val_ndcg@10": 0.27, "val_tv": 0.07},
            # c failed: no metrics
        }
        rows = rank_configurations(runs, metrics, "val_ndcg@10:max")
        assert [r["label"] for r in rows] == ["a", "b", "c"]
        assert rows[0]["val_ndcg@10"] == pytest.approx(0.31) and rows[0]["n_seeds"] == 2
        assert math.isnan(rows[2]["val_ndcg@10"]) and not rows[2]["feasible"] and rows[2]["n_seeds"] == 0

        rows = rank_configurations(runs, metrics, "val_ndcg@10:max", "val_tv<=0.1")
        assert [r["label"] for r in rows][:2] == ["b", "a"]
        assert rows[0]["feasible"] and not rows[1]["feasible"] and rows[0]["rank"] == 1

    def test_objective(self):
        assert parse_objective("val_loss") == ("val_loss", "min")
        assert parse_objective("val_ndcg@10") == ("val_ndcg@10", "max")
        with pytest.raises(ValueError):
            parse_objective("val_ndcg@10:best")


# ---------------------------------------------------------------------------
# CLI on the synthetic example (trained in-process for speed; same task ids)
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_env(tmp_path, monkeypatch):
    import luigi

    import examples.synthetic.data as synthetic_data
    from mars_rec.utils import files

    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(files, "OUTPUT_PATH", str(tmp_path / "output"))
    monkeypatch.setattr(synthetic_data, "BASE_DIR", str(tmp_path / "output" / "synthetic"))
    luigi.task_register.Register.clear_instance_cache()

    base = (ROOT / "examples" / "synthetic" / "run.toml").read_text().replace("epochs = 5", "epochs = 1")
    (tmp_path / "base.toml").write_text(base)
    (tmp_path / "grid.toml").write_text(
        "learning_rate = [0.01, 0.003]\n[recommender_extra_params]\nn_factors = [4, 8]\n"
    )

    calls = []

    def train_in_process(module_path, class_name, task_cls, config):
        calls.append(config)
        luigi.task_register.Register.clear_instance_cache()
        return luigi.build([task_cls(**config)], local_scheduler=True, log_level="WARNING")

    monkeypatch.setattr(cli_mod, "_train_sweep_run", train_in_process)
    return tmp_path, calls


def _sweep(*args):
    return CliRunner().invoke(cli_mod.cli, ["sweep", "--config", "base.toml", "--grid", "grid.toml", *args])


def test_grid_sweep_on_the_synthetic_example(synthetic_env):
    tmp_path, calls = synthetic_env
    dry = _sweep("--dry-run")
    assert dry.exit_code == 0, dry.output
    assert dry.output.count("(to train)") == 4 and not calls

    first = _sweep("--select", "val_loss:min")
    assert first.exit_code == 0, first.output
    assert len(calls) == 4 and "4 trained" in first.output
    (sweep_dir,) = (tmp_path / "output" / "sweeps").iterdir()
    record = json.loads((sweep_dir / "sweep.json").read_text())
    assert record["mode"] == "grid" and record["select"] == "val_loss:min" and len(record["runs"]) == 4
    table = pd.read_csv(sweep_dir / "sweep.csv")
    assert table["val_loss"].is_monotonic_increasing and table["rank"].tolist() == [1, 2, 3, 4]
    assert {"learning_rate", "recommender_extra_params.n_factors", "test_ndcg@10"} <= set(table.columns)

    # The dry run predicted the task ids the runs got.
    for run in record["runs"]:
        assert run["task_id"] in dry.output
        assert (
            tmp_path / "output" / "models" / "SupervisedModelTraining" / "results" / run["task_id"] / "_SUCCESS"
        ).exists()

    second = _sweep("--select", "val_loss:min")
    assert second.exit_code == 0, second.output
    assert len(calls) == 4 and "4 reused" in second.output  # nothing trained again

    again = load_sweep(sweep_dir.name)["runs"]
    assert [r["task_id"] for r in again] == [r["task_id"] for r in record["runs"]]
    assert {r["status"] for r in again} == {"reused"}
    res = CliRunner().invoke(cli_mod.cli, ["results", "--sweep", sweep_dir.name])
    assert res.exit_code == 0 and "Total: 4 run(s)" in res.output


def test_failure_stops_the_sweep(synthetic_env):
    tmp_path, calls = synthetic_env
    cli_mod_train = cli_mod._train_sweep_run

    def failing(module_path, class_name, task_cls, config):
        calls.append(config)
        return False

    cli_mod._train_sweep_run = failing
    try:
        res = _sweep("--mode", "one-at-a-time")
    finally:
        cli_mod._train_sweep_run = cli_mod_train
    assert res.exit_code == 1 and "1 failed, 3 skipped" in res.output and len(calls) == 1


@pytest.mark.parametrize(
    "grid, extra, message",
    [
        ("seed = [1, 2]\n", [], "--seeds"),
        ("learning_rat = [0.1]\n", [], "unknown parameter"),
        ("learning_rate = []\n", [], "empty list"),
        ("learning_rate = [0.1]\n", ["--select", "val_loss:best"], "must be"),
        ("learning_rate = [0.1]\n", ["--constraint", "val_tv=1"], "constraint clause"),
    ],
)
def test_errors(synthetic_env, grid, extra, message):
    tmp_path, _ = synthetic_env
    (tmp_path / "grid.toml").write_text(grid)
    res = _sweep(*extra)
    assert res.exit_code != 0 and message in res.output


def test_results_unknown_sweep(tmp_path, monkeypatch):
    from mars_rec.utils import files

    monkeypatch.setattr(files, "OUTPUT_PATH", str(tmp_path))
    res = CliRunner().invoke(cli_mod.cli, ["results", "--sweep", "nope"])
    assert res.exit_code != 0 and "not found" in res.output
