"""Tests for ``mars_rec.utils.checkpoint_sync`` and preemption-safe ``--resume``.

``gs://`` URIs go through a fake ``gcloud`` (``tests/_fixtures/bin/gcloud``)
that maps them to a local directory and logs every call, so the real command
lines are exercised without GCP.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest
import pytorch_lightning as pl
import torch

from mars_rec.simulation.training import SupervisedModelTraining
from mars_rec.utils import checkpoint_sync
from mars_rec.utils.files import get_history_path, get_last_checkpoint_path, get_success_marker_path

FAKE_BIN = Path(__file__).parent / "_fixtures" / "bin"
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the fake gcloud is a POSIX script")


@pytest.fixture
def fake_gcs(tmp_path, monkeypatch):
    root, log = tmp_path / "gcs", tmp_path / "gcloud.log"
    root.mkdir()
    monkeypatch.setenv("PATH", f"{FAKE_BIN}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GCS_ROOT", str(root))
    monkeypatch.setenv("FAKE_GCLOUD_LOG", str(log))

    def calls():
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return root, calls


@pytest.fixture
def run_dir(tmp_path):
    d = tmp_path / "run"
    (d / "model").mkdir(parents=True)
    (d / "model" / "last.ckpt").write_text("epoch 3")
    (d / "params.json").write_text("{}")
    return d


# ---------------------------------------------------------------------------
# URI resolution
# ---------------------------------------------------------------------------


class TestCheckpointUri:
    def test_own_variable_wins_over_vertex(self, monkeypatch):
        monkeypatch.setenv(checkpoint_sync.VERTEX_CHECKPOINT_ENV, "gs://b/vertex")
        monkeypatch.setenv(checkpoint_sync.CHECKPOINT_URI_ENV, "gs://b/mine")
        assert checkpoint_sync.checkpoint_uri() == "gs://b/mine"

    def test_vertex_checkpoint_dir(self, monkeypatch):
        monkeypatch.delenv(checkpoint_sync.CHECKPOINT_URI_ENV, raising=False)
        monkeypatch.setenv(checkpoint_sync.VERTEX_CHECKPOINT_ENV, "gs://b/base/checkpoints/")
        assert checkpoint_sync.checkpoint_uri() == "gs://b/base/checkpoints/"
        assert checkpoint_sync.run_uri("gs://b/base/checkpoints/", "T1") == "gs://b/base/checkpoints/T1"

    def test_unset(self, monkeypatch):
        monkeypatch.delenv(checkpoint_sync.CHECKPOINT_URI_ENV, raising=False)
        monkeypatch.delenv(checkpoint_sync.VERTEX_CHECKPOINT_ENV, raising=False)
        assert checkpoint_sync.checkpoint_uri() is None


# ---------------------------------------------------------------------------
# push / pull / remove
# ---------------------------------------------------------------------------


class TestGcs:
    def test_push_pull_remove_round_trip(self, fake_gcs, run_dir, tmp_path):
        root, calls = fake_gcs
        uri = "gs://bucket/job/checkpoints/T1"

        assert checkpoint_sync.push(str(run_dir), uri)
        assert (root / "bucket/job/checkpoints/T1/model/last.ckpt").read_text() == "epoch 3"

        restored = tmp_path / "new_vm" / "run"
        assert checkpoint_sync.pull(uri, str(restored))
        assert (restored / "model" / "last.ckpt").read_text() == "epoch 3"

        checkpoint_sync.remove(uri)
        assert not (root / "bucket/job/checkpoints/T1").exists()
        assert calls() == [
            ["storage", "rsync", "--recursive", str(run_dir), uri],
            ["storage", "ls", uri + "/"],
            ["storage", "rsync", "--recursive", uri, str(restored)],
            ["storage", "rm", "--recursive", uri],
        ]

    def test_pull_nothing_stored(self, fake_gcs, tmp_path):
        assert not checkpoint_sync.pull("gs://bucket/none/T1", str(tmp_path / "x"))
        assert not (tmp_path / "x").exists()

    def test_failures_are_logged_not_raised(self, fake_gcs, tmp_path, caplog):
        assert not checkpoint_sync.push(str(tmp_path / "missing"), "gs://bucket/T1")
        checkpoint_sync.remove("gs://bucket/never-written")
        assert "Could not mirror" in caplog.text and "not found" in caplog.text
        assert "Could not delete the checkpoint copy" in caplog.text

    def test_missing_gcloud_is_logged(self, run_dir, monkeypatch, caplog):
        monkeypatch.setenv("PATH", "/nonexistent")
        assert not checkpoint_sync.push(str(run_dir), "gs://bucket/T1")
        assert "Could not mirror" in caplog.text


class TestLocalDirectory:
    def test_round_trip(self, run_dir, tmp_path):
        remote = tmp_path / "shared" / "T1"
        assert checkpoint_sync.push(str(run_dir), str(remote))
        restored = tmp_path / "restored"
        assert checkpoint_sync.pull(str(remote), str(restored))
        assert (restored / "model" / "last.ckpt").read_text() == "epoch 3"
        checkpoint_sync.remove(str(remote))
        assert not remote.exists()
        assert not checkpoint_sync.pull(str(remote), str(tmp_path / "again"))


# ---------------------------------------------------------------------------
# Training: a preempted run resumes on a new machine
# ---------------------------------------------------------------------------


class _Crash(pl.Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch == 2:
            raise RuntimeError("preempted")


def _task(**overrides):
    from tests._fixtures.regression import build_training_task

    return build_training_task(**{"epochs": 4, "early_stopping_patience": 100, "resume": True, **overrides})


def _new_machine(tmp_path, monkeypatch, name):
    """Fresh working directory and dataset dir: nothing local survives."""
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    machine = tmp_path / name
    machine.mkdir()
    monkeypatch.setenv("MARS_TEST_DATASET_DIR", str(machine / "ds"))
    monkeypatch.chdir(machine)
    return machine


def test_preempted_run_resumes_on_a_new_machine(fake_gcs, tmp_path, monkeypatch, caplog):
    root, calls = fake_gcs
    monkeypatch.setenv(checkpoint_sync.CHECKPOINT_URI_ENV, "gs://bucket/job/checkpoints")

    # VM 1: mirrors the run after every epoch, then is preempted at epoch 2.
    _new_machine(tmp_path, monkeypatch, "vm1")
    monkeypatch.setattr(SupervisedModelTraining, "_get_extra_callbacks", lambda self: [_Crash()])
    task = _task()
    task.requires().run()
    with pytest.raises(RuntimeError, match="preempted"):
        task.run()
    remote = root / "bucket/job/checkpoints" / task.task_id
    assert torch.load(remote / "model" / "last.ckpt", weights_only=True)["epoch"] == 1
    pushes = [c for c in calls() if c[1] == "rsync" and c[3] == task.task_dir]
    assert len(pushes) == 2, "one upload per finished epoch"

    # VM 2: empty disk, same command.
    _new_machine(tmp_path, monkeypatch, "vm2")
    monkeypatch.setattr(SupervisedModelTraining, "_get_extra_callbacks", lambda self: [])
    retry = _task()
    assert not os.path.exists(retry.task_dir)
    retry.requires().run()
    with caplog.at_level("INFO", logger="mars_rec.simulation.training"):
        retry.run()

    assert "Restored the run state from gs://bucket/job/checkpoints/" in caplog.text
    assert "Resuming from model/last.ckpt: epochs 0-1 done" in caplog.text
    assert pd.read_csv(get_history_path(retry.task_dir))["epoch"].tolist() == [0, 1, 2, 3]
    assert os.path.exists(get_success_marker_path(retry.task_dir))
    assert not os.path.exists(get_last_checkpoint_path(retry.task_dir))
    assert not remote.exists(), "the remote state is deleted once the run succeeds"


def test_without_resume_nothing_is_mirrored(fake_gcs, tmp_path, monkeypatch):
    _, calls = fake_gcs
    monkeypatch.setenv(checkpoint_sync.CHECKPOINT_URI_ENV, "gs://bucket/job/checkpoints")
    _new_machine(tmp_path, monkeypatch, "vm")
    task = _task(resume=False)
    task.requires().run()
    task.run()
    assert calls() == []
