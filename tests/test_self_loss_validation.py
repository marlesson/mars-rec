"""Validation loss for self-loss models (``loss_function="dummy"``, issue #54)."""

from __future__ import annotations

import json
import logging
import random

import numpy as np
import pandas as pd
import pytest
import torch

from mars_rec.model.contract import ModelContractError
from mars_rec.utils.files import get_history_path, get_metadata_path, get_weights_path

OWN_LOSS = {
    "recommender_module_class": "tests._fixtures.self_loss_models.BPRSelfLoss",
    "loss_function": "dummy",
}
LEGACY = {
    "recommender_module_class": "tests._fixtures.self_loss_models.LegacyDummyBPR",
    "loss_function": "dummy",
}


# The synthetic example (offline, planted signal): a held-out BPR loss that goes down.
SYNTHETIC = dict(
    project="examples.synthetic.config.synthetic",
    recommender_extra_params={"n_factors": 8},
    epochs=5,
    batch_size=256,
    learning_rate=0.01,
    test_size=0.1,
    val_size=0.1,
    dataset_split_method="time",
    test_split_type="time",
    metrics=["loss"],
    early_stopping_patience=100,
    device="cpu",
    seed=42,
)


@pytest.fixture
def env(tmp_path, monkeypatch):
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    monkeypatch.chdir(tmp_path)  # the example writes its data under ./output
    return tmp_path


def _task(**overrides):
    import luigi

    from mars_rec.simulation.training import SupervisedModelTraining

    luigi.task_register.Register.clear_instance_cache()
    task = SupervisedModelTraining(**{**SYNTHETIC, **overrides})
    luigi.build([task.requires()], local_scheduler=True, log_level="ERROR")
    return task


def _rng_state():
    return random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state().clone()


def test_compute_loss_gives_a_real_validation_loss(env):
    task = _task(**OWN_LOSS)
    task.run()
    history = pd.read_csv(get_history_path(task.task_dir))
    val = history["val_loss"]
    assert val.is_monotonic_decreasing and val.iloc[-1] < 0.8 * val.iloc[0]
    assert (val > 0).all()  # a BPR loss, not the mean predicted score

    best = int(val.idxmin())
    with open(get_metadata_path(task.task_dir)) as f:
        assert json.load(f)["history"]["best_epoch"] == best
    assert torch.load(get_weights_path(task.task_dir), weights_only=True)["epoch"] == best


def test_validation_is_seeded_and_rng_neutral(env):
    task = _task(**OWN_LOSS)
    lit = task.create_lightning_module(task.create_module())
    inputs, targets = next(iter(task.get_val_generator()))
    lit.eval()
    torch.manual_seed(123)
    before = _rng_state()
    with torch.no_grad():
        first = lit.validation_step((inputs, targets), 0)
        second = lit.validation_step((inputs, targets), 0)
        other_batch = lit.validation_step((inputs, targets), 1)
    after = _rng_state()
    assert first.item() == second.item()  # same negatives every epoch
    assert other_batch.item() != first.item()  # each batch has its own draws
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and torch.equal(before[2], after[2])


def test_validation_does_not_change_training(env, monkeypatch):
    """The training trajectory is the same when validation draws nothing."""
    from mars_rec.torch.lightning_module import RecommenderLightningModule

    with_val = pd.read_csv(get_history_path(_run(**OWN_LOSS).task_dir))["loss"]

    original = RecommenderLightningModule._own_loss_step

    def no_draw(self, inputs, target, stage, batch_idx):
        if stage == "val":
            return torch.tensor(0.0), None
        return original(self, inputs, target, stage, batch_idx)

    monkeypatch.setattr(RecommenderLightningModule, "_own_loss_step", no_draw)
    without_val = pd.read_csv(get_history_path(_run(**OWN_LOSS, monitor_metric="loss").task_dir))["loss"]
    pd.testing.assert_series_equal(with_val, without_val)


def _run(**overrides):
    task = _task(**overrides)
    task.run()
    return task


@pytest.mark.parametrize(
    "overrides, setting",
    [
        ({}, "monitor_metric='val_loss'"),
        (
            {"monitor_metric": "loss", "lr_scheduler": "reduce_on_plateau"},
            "lr_scheduler_params.monitor='val_loss'",
        ),
    ],
)
def test_dummy_without_hook_cannot_monitor_val_loss(env, overrides, setting):
    task = _task(**LEGACY, **overrides)
    with pytest.raises(ModelContractError, match="has no compute_loss") as exc:
        task.run()
    assert setting in str(exc.value) and "val_ndcg@10" in str(exc.value)
    assert not pd.io.common.file_exists(get_history_path(task.task_dir))  # failed before training


def test_dummy_without_hook_and_another_monitor_trains(env):
    task = _run(**LEGACY, monitor_metric="loss")
    history = pd.read_csv(get_history_path(task.task_dir))
    assert "loss" in history and "val_loss" not in history  # no meaningless mean-score curve
    assert history["loss"].iloc[-1] < history["loss"].iloc[0]


def test_hook_replaces_a_configured_loss_with_a_warning(env, caplog):
    task = _task(**{**OWN_LOSS, "loss_function": "mse"})
    with caplog.at_level(logging.WARNING, logger="mars_rec.torch.lightning_module"):
        lit = task.create_lightning_module(task.create_module())
    assert "loss_function='mse' is not used" in caplog.text
    inputs, targets = next(iter(task.get_train_generator()))
    torch.manual_seed(0)
    loss = lit._shared_step((inputs, targets), "train")
    torch.manual_seed(0)
    assert loss.item() == pytest.approx(lit.module.compute_loss(tuple(inputs), targets).item())
