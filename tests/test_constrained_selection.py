"""Group exposure metrics in per-epoch validation and constrained epoch selection (issue #67)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from mars_rec.selection import (
    INFEASIBLE_OFFSET,
    Constraint,
    constrained_score,
    parse_constraints,
    select_epoch,
)
from mars_rec.utils.files import get_history_path, get_metadata_path, get_weights_path
from tests._fixtures.regression import build_training_task

# ---------------------------------------------------------------------------
# mars_rec.selection
# ---------------------------------------------------------------------------


class TestParse:
    def test_clauses(self):
        assert parse_constraints("val_exposure_tv@10<=0.1, val_coverage@10 >= 4e-1") == [
            Constraint("val_exposure_tv@10", "<=", 0.1),
            Constraint("val_coverage@10", ">=", 0.4),
        ]
        assert parse_constraints("") == [] and parse_constraints(None) == []
        assert str(parse_constraints("a<-2")[0]) == "a<-2"

    @pytest.mark.parametrize("bad", ["val_tv@10", "val_tv@10=<0.1", "val_tv@10<=x", "<=0.1"])
    def test_errors(self, bad):
        with pytest.raises(ValueError, match="<metric><op><value>"):
            parse_constraints(bad)


class TestScore:
    def test_violation_is_relative_and_strict_ops(self):
        assert Constraint("m", "<=", 0.1).violation(0.1) == 0
        assert Constraint("m", "<=", 0.1).violation(0.15) == pytest.approx(0.5)
        assert Constraint("m", ">=", 2.0).violation(1.0) == pytest.approx(0.5)
        assert Constraint("m", "<", 0.1).violation(0.1) > 0
        assert Constraint("m", ">", 0.1).violation(0.2) == 0
        assert math.isinf(Constraint("m", "<=", 0.1).violation(float("nan")))

    def test_feasible_beats_infeasible(self):
        c = parse_constraints("tv<=0.1")
        good, ok = constrained_score({"ndcg": 0.1, "tv": 0.05}, "ndcg", "max", c)
        bad, nok = constrained_score({"ndcg": 0.9, "tv": 0.2}, "ndcg", "max", c)
        assert ok and not nok and good == -0.1 and bad >= INFEASIBLE_OFFSET
        assert constrained_score({"loss": 3.0}, "loss", "min", []) == (3.0, True)
        with pytest.raises(ValueError, match="mode"):
            constrained_score({"loss": 3.0}, "loss", "up", [])


HISTORY = pd.DataFrame(
    {
        "epoch": [0, 1, 2, 3, 4],
        "val_ndcg@10": [0.10, 0.30, 0.25, 0.30, 0.40],
        "val_exposure_tv@10": [0.05, 0.09, 0.08, 0.10, 0.30],
    }
)


class TestSelectEpoch:
    def test_best_feasible_and_ties(self):
        epoch, feasible = select_epoch(HISTORY, "val_ndcg@10", "max", parse_constraints("val_exposure_tv@10<=0.1"))
        assert (epoch, feasible) == (1, True)  # epochs 1 and 3 tie at 0.30: the first is kept
        assert select_epoch(HISTORY, "val_ndcg@10", "max", []) == (4, True)

    def test_infeasible_keeps_the_closest(self):
        epoch, feasible = select_epoch(HISTORY, "val_ndcg@10", "max", parse_constraints("val_exposure_tv@10<=0.01"))
        assert (epoch, feasible) == (0, False)

    def test_several_clauses_and_min_mode(self):
        history = HISTORY.assign(val_loss=[0.9, 0.5, 0.4, 0.3, 0.2])
        constraints = parse_constraints("val_exposure_tv@10<=0.1,val_ndcg@10>=0.26")
        assert select_epoch(history, "val_loss", "min", constraints) == (3, True)

    def test_missing_monitor(self):
        assert select_epoch(HISTORY, "val_loss", "min", []) == (None, False)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

GROUPED = dict(project="tests._fixtures.grouped_project.grouped_project_config", epochs=4, early_stopping_patience=100)


def test_group_metrics_as_monitor_are_validated():
    build_training_task(**GROUPED, ranking_item_group_column="item_group", monitor_metric="val_exposure_tv@10")
    with pytest.raises(ValueError, match="monitor_mode='min'"):
        build_training_task(
            **GROUPED, ranking_item_group_column="item_group", monitor_metric="val_exposure_tv@10", monitor_mode="max"
        )
    with pytest.raises(ValueError, match="monitor_mode='max'"):
        build_training_task(**GROUPED, ranking_item_group_column="item_group", monitor_metric="val_recall_min@10")
    with pytest.raises(ValueError, match="set ranking_item_group_column"):
        build_training_task(**GROUPED, monitor_metric="val_exposure_tv@10")
    with pytest.raises(ValueError, match="set ranking_item_group_column"):
        build_training_task(**GROUPED, monitor_constraint="val_exposure_tv@10<=0.1")
    with pytest.raises(ValueError, match="<metric><op><value>"):
        build_training_task(**GROUPED, monitor_constraint="val_loss")


def test_task_ids_unchanged_at_defaults():
    plain = build_training_task(**GROUPED)
    assert build_training_task(**GROUPED, monitor_constraint="").task_id == plain.task_id
    assert build_training_task(**GROUPED, monitor_constraint="val_loss<=1").task_id != plain.task_id
    assert not plain.validation_ranking_enabled
    assert build_training_task(**GROUPED, monitor_constraint="val_loss<=1").selection_monitor == (
        "val_constrained_score",
        "min",
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    monkeypatch.setenv("MARS_TEST_DATASET_DIR", str(tmp_path / "ds"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _train(**overrides):
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    task = build_training_task(**{**GROUPED, **overrides})
    task.requires().run()
    task.run()
    return task


def _history(task) -> pd.DataFrame:
    return pd.read_csv(get_history_path(task.task_dir))


def _metadata(task) -> dict:
    with open(get_metadata_path(task.task_dir)) as f:
        return json.load(f)


def _weights(task):
    return torch.load(get_weights_path(task.task_dir), weights_only=True)


def test_group_column_logs_validation_exposure_without_changing_training(env):
    plain = _train()
    grouped = _train(ranking_item_group_column="item_group")
    assert "val_exposure_tv@10" not in _history(plain).columns
    history = _history(grouped)
    assert history["val_exposure_tv@10"].notna().sum() == 4  # one value per epoch
    assert {"val_ndcg@10", "val_group_share_low@10"} <= set(history.columns)
    # RNG-neutral: the same weights as without the per-epoch ranking.
    a, b = _weights(plain)["state_dict"], _weights(grouped)["state_dict"]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    np.testing.assert_allclose(_history(plain)["val_loss"], history["val_loss"])


def test_constrained_selection_matches_checkpoint_and_metadata(env):
    # On this fixture val_loss rises every epoch, so "the max val_loss" alone keeps the last epoch,
    # and a bound below it must keep an earlier one.
    reference = _history(_train(monitor_mode="max"))["val_loss"]
    assert reference.is_monotonic_increasing and reference.nunique() == len(reference)
    bound = float(reference.iloc[1:3].mean())  # epochs 0 and 1 are feasible
    task = _train(monitor_mode="max", monitor_constraint=f"val_loss<={bound}")
    history = _history(task)
    expected, feasible = select_epoch(history, "val_loss", "max", parse_constraints(task.monitor_constraint))
    assert (expected, feasible) == (1, True)
    meta = _metadata(task)["history"]
    assert meta["best_epoch"] == 1 and meta["best_epoch_feasible"] is True
    assert meta["constraint"] == f"val_loss<={bound:g}"
    assert _weights(task)["epoch"] == 1  # the checkpoint followed the same rule
    # Unchanged training: same curve as without the constraint.
    np.testing.assert_allclose(history["val_loss"], reference)


def test_infeasible_constraint_keeps_the_closest_epoch(env, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="mars_rec.simulation.training"):
        task = _train(monitor_mode="max", monitor_constraint="val_loss<=0.001")
    history = _history(task)
    closest = int(history["val_loss"].idxmin())  # smallest violation, not the max val_loss
    assert closest != int(history["val_loss"].idxmax())
    meta = _metadata(task)["history"]
    assert meta["best_epoch"] == closest and meta["best_epoch_feasible"] is False
    assert _weights(task)["epoch"] == closest
    assert "No epoch satisfies" in caplog.text


def test_group_metric_constraint_runs_the_validation_ranking(env):
    task = _train(ranking_item_group_column="item_group", monitor_constraint="val_exposure_tv@10<=1")
    meta = _metadata(task)["history"]
    assert meta["best_epoch_feasible"] is True
    assert meta["best_epoch"] == int(_history(task)["val_loss"].idxmin())


def test_monitoring_a_group_metric(env):
    task = _train(ranking_item_group_column="item_group", monitor_metric="val_exposure_tv@10")
    history = _history(task)
    assert _metadata(task)["history"]["best_epoch"] == int(history["val_exposure_tv@10"].idxmin())


def test_unknown_constraint_metric_fails_at_the_first_epoch(env):
    with pytest.raises(ValueError, match="does not log"):
        _train(monitor_constraint="val_nonexistent<=1")


def test_history_plot_and_results_follow_the_constraint():
    import matplotlib

    matplotlib.use("Agg")
    from mars_rec.cli import _best_epoch_metrics
    from mars_rec.utils.plot import plot_history, selected_epoch_row

    assert selected_epoch_row(HISTORY, "val_ndcg@10", "max") == 4
    assert selected_epoch_row(HISTORY, "val_ndcg@10", "max", "val_exposure_tv@10<=0.1") == 1
    fig = plot_history(HISTORY, monitor_metric="val_ndcg@10", monitor_mode="max", constraint="val_exposure_tv@10<=0.1")
    titles = [ax.get_title(loc="left") for sub in fig.subfigs for ax in sub.axes]  # panels live in a sub-figure
    assert any("constrained" in t for t in titles)
    params = {"monitor_metric": "val_ndcg@10", "monitor_mode": "max", "monitor_constraint": "val_exposure_tv@10<=0.1"}
    assert _best_epoch_metrics(HISTORY, params, {})["val_ndcg@10"] == 0.30
