"""Tests for ``accumulate_grad_batches``, ``torch_compile`` and task-id stability of new parameters."""

from __future__ import annotations

import os

import pytest
import torch

from mars_rec.inference import load_trained_model
from mars_rec.simulation.training import SupervisedModelTraining
from mars_rec.utils.files import get_weights_path
from tests._fixtures.regression import build_training_task

# Task ids produced by mars-rec 0.2.0, before these parameters existed. They must not
# change: the task id is the cache key of a run.
ID_020_DEFAULT = "SupervisedModelTraining____8____4ac61e724d"
ID_020_EPOCHS4_LR005 = "SupervisedModelTraining____8____498a4f4c5f"
ID_020_SYNTHETIC_RUN_TOML = "SupervisedModelTraining____256____fece62a00f"


class TestTaskIdStability:
    def test_existing_runs_keep_their_task_id(self):
        from mars_rec.run_config import load_run_config
        from mars_rec.simulation.training import SupervisedModelTraining

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        assert build_training_task().task_id == ID_020_DEFAULT
        assert build_training_task(epochs=4, learning_rate=0.05).task_id == ID_020_EPOCHS4_LR005
        toml = os.path.join(root, "examples", "synthetic", "run.toml")
        assert SupervisedModelTraining(**load_run_config(toml)).task_id == ID_020_SYNTHETIC_RUN_TOML

    def test_explicit_default_is_the_same_run(self):
        explicit = build_training_task(accumulate_grad_batches=1, torch_compile=False, torch_compile_params={})
        assert explicit.task_id == ID_020_DEFAULT

    @pytest.mark.parametrize(
        "override",
        [{"accumulate_grad_batches": 2}, {"torch_compile": True}, {"torch_compile_params": {"mode": "max-autotune"}}],
    )
    def test_non_default_value_is_a_different_run(self, override):
        assert build_training_task(**override).task_id != ID_020_DEFAULT

    def test_params_json_still_records_every_parameter(self):
        recorded = build_training_task().to_str_params()
        assert all(name in recorded for name in SupervisedModelTraining._ID_NEUTRAL_AT_DEFAULT)


@pytest.fixture
def env(tmp_path, monkeypatch):
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    monkeypatch.setenv("MARS_TEST_DATASET_DIR", str(tmp_path / "ds"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _train(**overrides):
    task = build_training_task(epochs=1, **overrides)
    task.requires().run()
    task.run()
    return task


def test_gradient_accumulation_takes_fewer_optimizer_steps(env):
    plain = _train()
    steps = torch.load(get_weights_path(plain.task_dir), weights_only=True)["global_step"]

    import luigi

    luigi.task_register.Register.clear_instance_cache()
    accumulated = _train(accumulate_grad_batches=2)
    assert accumulated.create_trainer().accumulate_grad_batches == 2
    accumulated_steps = torch.load(get_weights_path(accumulated.task_dir), weights_only=True)["global_step"]
    assert accumulated_steps == -(-steps // 2)  # ceil: the last partial group still steps


def test_torch_compile_trains_and_the_checkpoint_loads_uncompiled(env, monkeypatch):
    calls = []
    real_compile = torch.compile

    def spy(fn, **kwargs):
        calls.append(kwargs)
        return real_compile(fn, **kwargs)

    monkeypatch.setattr(torch, "compile", spy)
    task = _train(torch_compile=True, torch_compile_params={"backend": "eager"})
    assert calls == [{"backend": "eager"}]

    # The checkpoint has the plain model's keys, so inference loads it as usual.
    state = torch.load(get_weights_path(task.task_dir), weights_only=True)["state_dict"]
    assert not any("_orig_mod" in key for key in state)
    model, *_ = load_trained_model(task.task_dir)
    assert isinstance(model, torch.nn.Module)


def test_subclass_can_make_its_own_parameter_id_neutral():
    import luigi

    class ProjectTraining(SupervisedModelTraining):
        _ID_NEUTRAL_AT_DEFAULT = SupervisedModelTraining._ID_NEUTRAL_AT_DEFAULT + ("my_flag",)
        my_flag = luigi.BoolParameter(default=False)

    from tests._fixtures.regression import TRAINING_PARAMS

    plain = ProjectTraining(**TRAINING_PARAMS)
    flagged = ProjectTraining(**TRAINING_PARAMS, my_flag=True)
    assert "my_flag" not in plain.to_str_params(only_significant=True)
    assert flagged.task_id != plain.task_id


def test_invalid_accumulation_fails_when_the_task_is_built():
    with pytest.raises(ValueError, match="accumulate_grad_batches must be >= 1, got 0"):
        build_training_task(accumulate_grad_batches=0)


def test_compiled_model_stays_picklable(env):
    """DNS samplers ship the live model to DataLoader workers (pickled under ``spawn``)."""
    import pickle

    task = build_training_task(torch_compile=True, torch_compile_params={"backend": "eager"})
    task.requires().run()
    module = task._compile_for_training(task.create_module())
    clone = pickle.loads(pickle.dumps(module))
    assert set(clone.state_dict()) == set(module.state_dict())
