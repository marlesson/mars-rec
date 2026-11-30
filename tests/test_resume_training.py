"""Tests for resumable training (``resume=True`` / ``mars-rec run supervised --resume``)."""

from __future__ import annotations

import os

import pandas as pd
import pytorch_lightning as pl
import pytest
import torch

from mars_rec.simulation.training import SupervisedModelTraining
from mars_rec.utils.files import (
    get_history_path,
    get_last_checkpoint_path,
    get_lightning_metrics_path,
    get_success_marker_path,
    get_weights_path,
)
from tests._fixtures.regression import build_training_task

EPOCHS = 4


class _Crash(pl.Callback):
    """Stands in for a preemption: fails when ``epoch`` starts (after the previous one was checkpointed)."""

    def __init__(self, epoch: int) -> None:
        self.epoch = epoch

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch == self.epoch:
            raise RuntimeError("preempted")


@pytest.fixture
def env(tmp_path, monkeypatch):
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    monkeypatch.setenv("MARS_TEST_DATASET_DIR", str(tmp_path / "ds"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _task(**overrides):
    return build_training_task(epochs=EPOCHS, early_stopping_patience=100, **overrides)


def _crash_at(monkeypatch, epoch):
    monkeypatch.setattr(SupervisedModelTraining, "_get_extra_callbacks", lambda self: [_Crash(epoch)])


def test_resume_is_not_part_of_the_task_id():
    assert _task(resume=True).task_id == _task().task_id


def test_without_resume_a_failed_run_is_deleted_and_no_last_checkpoint(env, monkeypatch):
    task = _task()
    task.requires().run()
    _crash_at(monkeypatch, 2)
    with pytest.raises(RuntimeError, match="preempted"):
        task.run()
    assert not os.path.exists(task.task_dir)


def test_killed_run_resumes_from_last_epoch(env, monkeypatch, caplog):
    task = _task(resume=True)
    task.requires().run()

    # Attempt 1: dies when epoch 2 starts, after epochs 0-1 were checkpointed.
    _crash_at(monkeypatch, 2)
    with pytest.raises(RuntimeError, match="preempted"):
        task.run()
    last = get_last_checkpoint_path(task.task_dir)
    assert os.path.exists(last), "resume=True keeps the run directory"
    assert torch.load(last, weights_only=True)["epoch"] == 1
    assert not os.path.exists(get_success_marker_path(task.task_dir))

    # Attempt 2: the same task continues at epoch 2.
    monkeypatch.setattr(SupervisedModelTraining, "_get_extra_callbacks", lambda self: [])
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    retry = _task(resume=True)
    assert retry.task_id == task.task_id
    with caplog.at_level("INFO", logger="mars_rec.simulation.training"):
        retry.run()

    assert "Resuming from model/last.ckpt: epochs 0-1 done" in caplog.text
    raw = pd.read_csv(get_lightning_metrics_path(retry.task_dir))
    assert sorted(raw["epoch"].unique()) == [2, 3], "only the remaining epochs were trained"
    history = pd.read_csv(get_history_path(retry.task_dir))
    assert history["epoch"].tolist() == list(range(EPOCHS)), "history.csv covers the whole run"
    assert history["val_loss"].notna().all()

    assert os.path.exists(get_success_marker_path(retry.task_dir))
    # The kept model is still the best epoch of the *whole* run: the resumed
    # checkpoint callback knew the pre-crash best score.
    best_epoch = int(history["val_loss"].idxmin())
    assert torch.load(get_weights_path(retry.task_dir), weights_only=True)["epoch"] == best_epoch
    assert not os.path.exists(last), "resume state is removed once the run succeeds"
    assert retry.complete()


def test_resume_without_checkpoint_trains_from_scratch(env, caplog):
    task = _task(resume=True)
    task.requires().run()
    with caplog.at_level("INFO", logger="mars_rec.simulation.training"):
        task.run()
    assert "no model/last.ckpt yet, training from scratch" in caplog.text
    assert pd.read_csv(get_history_path(task.task_dir))["epoch"].tolist() == list(range(EPOCHS))
    assert not os.path.exists(get_last_checkpoint_path(task.task_dir))
