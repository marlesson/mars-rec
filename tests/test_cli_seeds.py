"""Tests for multi-seed runs: ``run supervised --seeds``, ``results --group-seeds`` and best-epoch metrics."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod

BASE_PARAMS = {
    "project": "pkg.config.proj",
    "recommender_module_class": "pkg.model.M",
    "loss_function": "bce",
    "optimizer": "adam",
    "learning_rate": 0.01,
    "epochs": 10,
    "batch_size": 32,
    "recommender_extra_params": {"n_factors": 8},
    "monitor_metric": "val_loss",
    "monitor_mode": "min",
}


def _run_dir(parent: Path, task_id: str, *, seed=42, history=None, metadata=None, **params) -> Path:
    d = parent / task_id
    d.mkdir()
    (d / "params.json").write_text(json.dumps({**BASE_PARAMS, "seed": seed, **params}))
    if history is not None:
        pd.DataFrame(history).to_csv(d / "history.csv", index=False)
    if metadata is not None:
        (d / "metadata.json").write_text(json.dumps(metadata))
    return d


# ---------------------------------------------------------------------------
# Best-epoch metrics
# ---------------------------------------------------------------------------


EARLY_STOPPED = {"epoch": [0, 1, 2, 3], "loss": [0.9, 0.7, 0.6, 0.5], "val_loss": [0.5, 0.3, 0.4, 0.45]}


class TestBestEpochMetrics:
    def test_history_best_row_not_last(self, tmp_path):
        """Early stopping leaves the last epoch `patience` epochs past the kept checkpoint."""
        run = cli_mod._load_run(str(_run_dir(tmp_path, "R", history=EARLY_STOPPED)))
        assert run["best_metrics"]["val_loss"] == 0.3
        assert run["best_metrics"]["loss"] == 0.7
        assert run["best_metrics"]["total_epochs"] == 4

    def test_monitor_mode_max(self, tmp_path):
        history = {"epoch": [0, 1, 2], "val_ndcg": [0.1, 0.4, 0.2], "val_loss": [0.5, 0.6, 0.4]}
        d = _run_dir(tmp_path, "R", history=history, monitor_metric="val_ndcg", monitor_mode="max")
        assert cli_mod._load_run(str(d))["best_metrics"]["val_ndcg"] == 0.4

    def test_metadata_best_metrics_win(self, tmp_path):
        meta = {"history": {"best_epoch": 2, "best_metrics": {"loss": 0.6, "val_loss": 0.4}}}
        run = cli_mod._load_run(str(_run_dir(tmp_path, "R", history=EARLY_STOPPED, metadata=meta)))
        assert run["best_metrics"]["val_loss"] == 0.4 and run["best_metrics"]["loss"] == 0.6

    def test_missing_monitor_column_falls_back_to_last_epoch(self, tmp_path):
        d = _run_dir(tmp_path, "R", history={"epoch": [0, 1], "loss": [0.9, 0.8]})
        assert cli_mod._load_run(str(d))["best_metrics"]["loss"] == 0.8


# ---------------------------------------------------------------------------
# results --group-seeds
# ---------------------------------------------------------------------------


@pytest.fixture
def seeded_results(tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    ndcg = {1: 0.30, 2: 0.34, 3: 0.32}
    for seed, value in ndcg.items():
        _run_dir(
            results,
            f"Run_lr001_s{seed}",
            seed=seed,
            history={"epoch": [0, 1], "val_loss": [0.5, 0.4 + seed / 100]},
            metadata={"ranking_metrics": {"ndcg@10": value}},
        )
    _run_dir(
        results,
        "Run_lr01_s1",
        seed=1,
        learning_rate=0.1,
        history={"epoch": [0, 1], "val_loss": [0.5, 0.2]},
        metadata={"ranking_metrics": {"ndcg@10": 0.25}},
    )
    monkeypatch.setattr(cli_mod, "_get_results_dir", lambda: str(results))
    return ndcg


class TestGroupSeeds:
    def test_aggregates_runs_that_differ_only_in_seed(self, seeded_results):
        result = CliRunner().invoke(cli_mod.cli, ["results", "--group-seeds", "--metric", "ndcg@10"])
        assert result.exit_code == 0, result.output
        values = list(seeded_results.values())
        expected = f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}"  # 0.3200 ± 0.0200
        assert expected == "0.3200 ± 0.0200"
        assert expected in result.output
        assert "1,2,3" in result.output and "(+2)" in result.output
        assert "Total: 2 configuration(s), 4 run(s)" in result.output

    def test_single_seed_group_prints_plain_value(self, seeded_results):
        result = CliRunner().invoke(cli_mod.cli, ["results", "--group-seeds", "--metric", "ndcg@10"])
        line = next(ln for ln in result.output.splitlines() if "Run_lr01_s1" in ln)
        assert "0.25" in line and "±" not in line

    def test_sort_uses_the_mean(self, seeded_results):
        result = CliRunner().invoke(
            cli_mod.cli, ["results", "--group-seeds", "--metric", "ndcg@10", "--sort-by", "ndcg@10"]
        )
        rows = [ln for ln in result.output.splitlines() if "Run_" in ln]
        assert "Run_lr01_s1" in rows[0]  # 0.25 < mean 0.32

    def test_without_flag_every_run_is_listed(self, seeded_results):
        result = CliRunner().invoke(cli_mod.cli, ["results", "--metric", "ndcg@10"])
        assert "Total: 4 run(s)" in result.output and "±" not in result.output


# ---------------------------------------------------------------------------
# run supervised --seeds
# ---------------------------------------------------------------------------


@pytest.fixture
def luigi_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli_mod.subprocess, "run", lambda cmd, env: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0)
    )
    return calls


class TestRunSeeds:
    def test_one_run_per_seed(self, luigi_calls):
        result = CliRunner().invoke(cli_mod.cli, ["run", "supervised", "--seeds", "3,1,2", "--epochs", "5"])
        assert result.exit_code == 0, result.output
        assert [c[c.index("--seed") + 1] for c in luigi_calls] == ["3", "1", "2"]
        assert all(c[-5:-3] == ["--epochs", "5"] for c in luigi_calls)
        assert "Finished 3 seeds" in result.output

    def test_no_cache_invalidates_every_seed(self, luigi_calls, monkeypatch):
        invalidated = []
        monkeypatch.setattr(cli_mod, "_invalidate_supervised_cache", lambda args, **kw: invalidated.append(args))
        result = CliRunner().invoke(cli_mod.cli, ["run", "supervised", "--seeds", "1,2", "--no-cache"])
        assert result.exit_code == 0, result.output
        assert invalidated == [("--seed", "1"), ("--seed", "2")]

    def test_stops_at_first_failure(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            cli_mod.subprocess, "run", lambda cmd, env: calls.append(cmd) or subprocess.CompletedProcess(cmd, 30)
        )
        result = CliRunner().invoke(cli_mod.cli, ["run", "supervised", "--seeds", "1,2,3"])
        assert result.exit_code == 30 and len(calls) == 1

    @pytest.mark.parametrize(
        "argv, message",
        [
            (["--seeds", "1,2", "--seed", "3"], "cannot be combined"),
            (["--seeds", "1,2", "--seed=3"], "cannot be combined"),
            (["--seeds", "1,x"], "comma-separated integers"),
            (["--seeds", "1,1"], "duplicate seeds"),
            (["--seeds", ","], "no seed given"),
        ],
    )
    def test_rejects(self, luigi_calls, argv, message):
        result = CliRunner().invoke(cli_mod.cli, ["run", "supervised", *argv])
        assert result.exit_code == 2 and message in result.output
        assert luigi_calls == []
