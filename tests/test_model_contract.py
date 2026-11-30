"""Tests for ``mars_rec.model.contract`` — fail-fast model / project / loss checks."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch
import torch.nn as nn

from mars_rec.meta_config import Column, IOType, ProjectConfig
from mars_rec.model.abstract import RecommenderModule
from mars_rec.model.contract import (
    ModelContractError,
    check_forward_signature,
    check_output_shape,
    preserved_random_state,
    validate_model_contract,
)
from mars_rec.torch.lightning_module import RecommenderLightningModule
from tests._fixtures.dummy_project import DummyPrep, InteractionsDataset

B = 4


# ---------------------------------------------------------------------------
# Models (also importable by dotted path for the training tests)
# ---------------------------------------------------------------------------


class _Base(RecommenderModule):
    def __init__(self, project_config, index_mapping, n_factors: int = 4, **kwargs):
        super().__init__(project_config, index_mapping)
        self.user = nn.Embedding(self._n_users, n_factors)
        self.item = nn.Embedding(self._n_items, n_factors)
        self.norm = nn.BatchNorm1d(1)
        self.drop = nn.Dropout(0.5)


class ColumnModel(_Base):
    """[B, 1] output: the classic silent broadcast with mse."""

    def forward(self, user_ids, item_ids):
        return (self.user(user_ids) * self.item(item_ids)).sum(-1, keepdim=True)


class GoodModel(_Base):
    def forward(self, user_ids, item_ids):
        score = (self.drop(self.user(user_ids)) * self.item(item_ids)).sum(-1, keepdim=True)
        return torch.sigmoid(self.norm(score)).squeeze(-1)


class ThreeInputModel(_Base):
    def forward(self, user_ids, item_ids, price):
        return (self.user(user_ids) * self.item(item_ids)).sum(-1)


class BrokenModel(_Base):
    def forward(self, user_ids, item_ids):
        return self.user(user_ids).view(-1, 3)  # 16 values do not fit rows of 3


def _lit(module, loss_fn=None):
    return RecommenderLightningModule(
        module,
        torch.optim.SGD(module.parameters(), lr=0.1),
        loss_fn or nn.MSELoss(),
        metric_names=["loss"],
    )


@pytest.fixture
def config():
    return ProjectConfig(
        base_dir="/tmp/contract",
        prepare_data_frames_task=DummyPrep,
        dataset_class=InteractionsDataset,
        user_column=Column("user_id", IOType.INDEXABLE),
        item_column=Column("item_id", IOType.INDEXABLE),
        other_input_columns=[],
        output_column=Column("label", IOType.NUMBER),
    )


@pytest.fixture
def index_mapping():
    return {"user_id": {f"u{i}": i + 3 for i in range(5)}, "item_id": {f"i{i}": i + 3 for i in range(9)}}


@pytest.fixture
def batch():
    inputs = (torch.tensor([3, 4, 5, 6]), torch.tensor([3, 4, 5, 6]))
    return inputs, torch.tensor([1.0, 0.0, 1.0, 0.0])


# ---------------------------------------------------------------------------
# check_forward_signature
# ---------------------------------------------------------------------------


class TestForwardSignature:
    def test_matching_signature(self, config, index_mapping):
        check_forward_signature(GoodModel(config, index_mapping), 2)

    def test_too_many_inputs_names_the_columns(self, config, index_mapping):
        with pytest.raises(ModelContractError, match=r"accepts 2 .* yields 3: user_id, item_id, price"):
            check_forward_signature(GoodModel(config, index_mapping), 3, ["user_id", "item_id", "price"])

    def test_too_few_inputs(self, config, index_mapping):
        with pytest.raises(ModelContractError, match=r"forward\(user_ids, item_ids, price\) accepts 3"):
            check_forward_signature(ThreeInputModel(config, index_mapping), 2)

    def test_defaults_and_varargs(self):
        class Optional_(nn.Module):
            def forward(self, a, b, c=None):
                return a

        class VarArgs(nn.Module):
            def forward(self, *features):
                return features[0]

        check_forward_signature(Optional_(), 2)
        check_forward_signature(Optional_(), 3)
        check_forward_signature(VarArgs(), 7)
        with pytest.raises(ModelContractError, match="accepts 2 to 3"):
            check_forward_signature(Optional_(), 4)


# ---------------------------------------------------------------------------
# check_output_shape
# ---------------------------------------------------------------------------


class TestOutputShape:
    target = torch.zeros(B)

    @pytest.mark.parametrize("loss", ["mse", "bce", "bce_logits", "bce_logits_smooth", "implicit_feedback_bce"])
    def test_pointwise_column_output_suggests_squeeze(self, loss):
        with pytest.raises(ModelContractError, match=r"\(4, 1\).*squeeze"):
            check_output_shape(torch.zeros(B, 1), self.target, loss)

    def test_pointwise_ok(self):
        check_output_shape(torch.zeros(B), self.target, "mse")

    def test_ce_needs_2d(self):
        with pytest.raises(ModelContractError, match="n_classes"):
            check_output_shape(torch.zeros(B), torch.zeros(B, dtype=torch.long), "ce")

    def test_ce_needs_enough_classes(self):
        target = torch.tensor([0, 1, 2, 9])
        with pytest.raises(ModelContractError, match="target index 9"):
            check_output_shape(torch.zeros(B, 5), target, "ce")
        check_output_shape(torch.zeros(B, 10), target, "ce")

    def test_focal_accepts_1d_and_2d(self):
        check_output_shape(torch.zeros(B), self.target, "focal_loss")
        check_output_shape(torch.zeros(B, 3), self.target, "focal_loss")
        with pytest.raises(ModelContractError):
            check_output_shape(torch.zeros(B, 1, 1), self.target, "focal_loss")

    def test_other_losses_are_left_to_the_dry_run(self):
        check_output_shape(torch.zeros(B, 7, 3), self.target, "infonce")
        check_output_shape(object(), self.target, "my_custom_loss")

    def test_non_tensor_for_pointwise(self):
        with pytest.raises(ModelContractError, match="returned tuple"):
            check_output_shape((torch.zeros(B),), self.target, "bce")


# ---------------------------------------------------------------------------
# validate_model_contract
# ---------------------------------------------------------------------------


class TestValidateModelContract:
    def test_good_model_passes(self, config, index_mapping, batch):
        validate_model_contract(_lit(GoodModel(config, index_mapping)), batch, "mse", ["user_id", "item_id"])

    def test_column_output_with_mse_is_caught(self, config, index_mapping, batch):
        with pytest.raises(ModelContractError, match="squeeze"):
            validate_model_contract(_lit(ColumnModel(config, index_mapping)), batch, "mse")

    def test_forward_error_lists_the_inputs(self, config, index_mapping, batch):
        with pytest.raises(ModelContractError, match=r"BrokenModel.forward\(\) failed[\s\S]*0. user_id: \(4,\) int64"):
            validate_model_contract(_lit(BrokenModel(config, index_mapping)), batch, "mse", ["user_id", "item_id"])

    def test_loss_error_is_wrapped(self, config, index_mapping, batch):
        class Exploding(nn.Module):
            def forward(self, input, target):
                raise RuntimeError("boom")

        with pytest.raises(ModelContractError, match=r"training step failed with loss 'custom'.*boom"):
            validate_model_contract(_lit(GoodModel(config, index_mapping), Exploding()), batch, "custom")

    def test_non_scalar_loss(self, config, index_mapping, batch):
        with pytest.raises(ModelContractError, match="scalar"):
            validate_model_contract(
                _lit(GoodModel(config, index_mapping), nn.MSELoss(reduction="none")), batch, "custom"
            )

    def test_leaves_model_and_rngs_untouched(self, config, index_mapping, batch):
        module = GoodModel(config, index_mapping)
        module.train()
        before = {k: v.clone() for k, v in module.state_dict().items()}
        torch.manual_seed(0), np.random.seed(0), random.seed(0)

        validate_model_contract(_lit(module), batch, "mse")

        assert module.training
        for key, value in module.state_dict().items():  # BatchNorm running stats included
            assert torch.equal(value, before[key]), key
        torch.manual_seed(0), np.random.seed(0), random.seed(0)
        expected = (torch.rand(1).item(), np.random.rand(), random.random())
        torch.manual_seed(0), np.random.seed(0), random.seed(0)
        validate_model_contract(_lit(module), batch, "mse")
        assert (torch.rand(1).item(), np.random.rand(), random.random()) == expected

    def test_preserved_random_state(self):
        np.random.seed(1)
        expected = np.random.rand()
        np.random.seed(1)
        with preserved_random_state():
            np.random.rand(100), torch.rand(100), random.random()
        assert np.random.rand() == expected


# ---------------------------------------------------------------------------
# SupervisedModelTraining integration
# ---------------------------------------------------------------------------


@pytest.fixture
def training_env(tmp_path, monkeypatch):
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    monkeypatch.setenv("MARS_TEST_DATASET_DIR", str(tmp_path / "ds"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _task(**overrides):
    from tests._fixtures.regression import build_training_task

    return build_training_task(epochs=1, **overrides)


class TestTrainingIntegration:
    def test_training_fails_before_fit_on_column_output(self, training_env):
        task = _task(recommender_module_class=f"{__name__}.ColumnModel")
        task.requires().run()
        with pytest.raises(ModelContractError, match="squeeze"):
            task.run()
        assert not task.complete()

    def test_training_fails_on_signature_mismatch(self, training_env):
        task = _task(recommender_module_class=f"{__name__}.ThreeInputModel")
        task.requires().run()
        with pytest.raises(ModelContractError, match="yields 2: user_id, item_id"):
            task.run()

    def test_missing_csv_column_names_it(self, training_env, monkeypatch):
        from tests._fixtures import dummy_project

        bad = ProjectConfig(
            base_dir="/tmp/contract",
            prepare_data_frames_task=DummyPrep,
            dataset_class=InteractionsDataset,
            user_column=Column("user_id", IOType.INDEXABLE),
            item_column=Column("item_id", IOType.INDEXABLE),
            other_input_columns=[Column("price", IOType.NUMBER)],
            output_column=Column("label", IOType.NUMBER),
        )
        monkeypatch.setattr(dummy_project, "bad_project_config", bad, raising=False)
        task = _task(project="tests._fixtures.dummy_project.bad_project_config")
        task.requires().run()
        with pytest.raises(ValueError, match=r"lacks column\(s\) \['price'\].*has: \['user_id', 'item_id', 'label'"):
            task.run()
