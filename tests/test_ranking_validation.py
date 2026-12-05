"""Tests for selecting epochs by a validation ranking metric (``monitor_metric="val_ndcg@10"``)."""

from __future__ import annotations

import json
import os

import pandas as pd
import pytest
import torch

from mars_rec.utils.files import get_history_path, get_metadata_path, get_weights_path
from tests._fixtures.regression import build_training_task

RANKING = {"monitor_metric": "val_ndcg@10", "monitor_mode": "max"}


@pytest.mark.parametrize(
    "monitor, expected",
    [
        ("val_ndcg@10", "ndcg@10"),
        ("val_recall@20", "recall@20"),
        ("val_coverage@5", "coverage@5"),
        ("val_hit_rate@3", "hit_rate@3"),
        ("val_loss", None),
        ("ndcg@10", None),
        ("val_ndcg", None),
        ("val_unknown@10", None),
    ],
)
def test_monitored_ranking_metric(monitor, expected):
    mode = "max" if expected else "min"
    task = build_training_task(monitor_metric=monitor, monitor_mode=mode, ranking_ks=[3, 5, 10, 20])
    assert task.monitored_ranking_metric == expected


def test_accuracy_metric_requires_max_mode():
    with pytest.raises(ValueError, match="set monitor_mode='max'"):
        build_training_task(monitor_metric="val_ndcg@10")  # monitor_mode defaults to "min"
    build_training_task(monitor_metric="val_gini@10", monitor_mode="min")  # lower-is-better is allowed


def test_sample_size_is_not_part_of_the_task_id():
    assert build_training_task(val_ranking_sample_size=50).task_id != build_training_task().task_id
    assert build_training_task(val_ranking_sample_size=2000).task_id == build_training_task().task_id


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
    task = build_training_task(**{"epochs": 3, "early_stopping_patience": 100, **overrides})
    task.requires().run()
    task.run()
    return task


def test_epochs_are_selected_by_the_validation_ranking_metric(env):
    task = _train(**RANKING)
    history = pd.read_csv(get_history_path(task.task_dir))
    assert "val_ndcg@10" in history and history["val_ndcg@10"].between(0, 1).all()
    assert {"val_recall@10", "val_coverage@10"} <= set(history.columns)

    best = int(history["val_ndcg@10"].idxmax())
    with open(get_metadata_path(task.task_dir)) as f:
        assert json.load(f)["history"]["best_epoch"] == best
    assert torch.load(get_weights_path(task.task_dir), weights_only=True)["epoch"] == best


def test_ranking_validation_does_not_change_training(env):
    """Same training trajectory: the evaluation restores every random generator."""
    plain = pd.read_csv(get_history_path(_train().task_dir))
    ranked = pd.read_csv(get_history_path(_train(**RANKING).task_dir))
    pd.testing.assert_series_equal(plain["loss"], ranked["loss"])
    pd.testing.assert_series_equal(plain["val_loss"], ranked["val_loss"])


def test_not_computed_unless_monitored(env):
    history = pd.read_csv(get_history_path(_train().task_dir))
    assert not any(c.startswith("val_ndcg") for c in history.columns)


def test_needs_a_validation_split(env):
    task = build_training_task(**RANKING)
    task.requires().run()
    task._val_data_frame = task.val_data_frame.iloc[0:0]
    with pytest.raises(ValueError, match="needs a validation split"):
        task._validation_ranking_metrics(task.create_module())


def test_setup_is_built_once(env, monkeypatch):
    task = build_training_task(**RANKING)
    task.requires().run()
    calls = []
    original = task._prepare_ranking_queries
    monkeypatch.setattr(task, "_prepare_ranking_queries", lambda *a, **k: calls.append(1) or original(*a, **k))
    module = task.create_module()
    first = task._validation_ranking_metrics(module)
    second = task._validation_ranking_metrics(module)
    assert first == second and len(calls) == 1
    assert os.path.exists(task.val_data_frame_path)
