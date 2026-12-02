"""Paired negatives for pairwise losses (issue #66): per-user BPR / RankNet / LambdaRank."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mars_rec.data import dataset as D
from mars_rec.torch.data import FasterBatchSampler
from mars_rec.torch.loss import BPRLoss, LambdaRankLoss, RankNetLoss
from tests._fixtures.negative_sampler_cases import _config, _df, _dns, _index_mapping


def _paired(cls=D.InteractionsWithNegativeItemGenerationDataset, k=2, **kwargs):
    return cls(
        _df(),
        None,
        _config(),
        _index_mapping(),
        negative_proportion=0.5,
        negative_pairing="paired",
        negatives_per_positive=k,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Dataset layout
# ---------------------------------------------------------------------------


class TestPairedDataset:
    @pytest.mark.parametrize(
        "build",
        [
            lambda: _paired(),
            lambda: _paired(D.InteractionsWithPopularityBasedNegativeSamplingDataset),
            lambda: _dns(_paired(D.InteractionsWithDynamicNegativeMiningDataset, candidates_per_slot=3)),
            lambda: _paired(D.InteractionsWithGroupFairNegativeSamplingDataset, group_column="item_group"),
        ],
        ids=["uniform", "popularity", "dns", "group_fair"],
    )
    def test_every_negative_shares_its_positive_row(self, build):
        ds = build()
        df = _df()
        n, size = len(df), ds.group_size
        assert size == 3 and len(ds) == n * size
        np.random.seed(0)
        (users, items), labels = ds[list(range(len(ds)))]
        users, items, labels = users.reshape(n, size), items.reshape(n, size), labels.reshape(n, size)
        np.testing.assert_array_equal(labels[:, 0], 1.0)
        np.testing.assert_array_equal(labels[:, 1:], 0.0)
        np.testing.assert_array_equal(users, np.repeat(users[:, :1], size, axis=1))  # same user per group
        np.testing.assert_array_equal(users[:, 0], df["user_id"].to_numpy())
        np.testing.assert_array_equal(items[:, 0], df["item_id"].to_numpy())

    def test_rows_come_back_in_the_requested_order(self):
        ds = _paired()
        order = [7, 0, 5, 3, 1]  # groups 2, 0, 1, 1, 0
        np.random.seed(1)
        (users, _), labels = ds[order]
        df = _df()
        np.testing.assert_array_equal(labels, [0, 1, 0, 1, 0])
        np.testing.assert_array_equal(users, df["user_id"].to_numpy()[[2, 0, 1, 1, 0]])
        (only_pos, _), lab = ds[[0, 3]]
        np.testing.assert_array_equal(lab, [1, 1])

    def test_random_layout_is_unchanged_and_bad_values(self):
        ds = D.InteractionsWithNegativeItemGenerationDataset(_df(), None, _config(), _index_mapping(), 0.5)
        assert ds.group_size == 1 and len(ds) == 60
        with pytest.raises(ValueError, match="negative_pairing"):
            D.InteractionsWithNegativeItemGenerationDataset(
                _df(), None, _config(), _index_mapping(), 0.5, negative_pairing="nope"
            )
        with pytest.raises(ValueError, match="negatives_per_positive"):
            _paired(k=0)


class TestGroupBatchSampler:
    def test_shuffle_keeps_whole_groups(self):
        ds = _paired(k=2)
        sampler = FasterBatchSampler(ds, batch_size=10, shuffle=True, group_size=3)
        assert sampler.batch_size == 9
        torch.manual_seed(0)
        batches = list(sampler)
        flat = [i for b in batches for i in b]
        assert sorted(flat) == list(range(len(ds)))
        for batch in batches:
            assert len(batch) % 3 == 0
            groups = np.asarray(batch).reshape(-1, 3)
            np.testing.assert_array_equal(groups % 3, np.tile([0, 1, 2], (len(groups), 1)))
            np.testing.assert_array_equal(groups // 3, np.repeat(groups[:, :1] // 3, 3, axis=1))
        assert flat != list(range(len(ds)))

    def test_small_batch_and_errors(self):
        ds = _paired(k=2)
        assert FasterBatchSampler(ds, batch_size=2, group_size=3).batch_size == 3
        with pytest.raises(ValueError, match="sample_weights"):
            FasterBatchSampler(ds, 6, sample_weights=torch.ones(len(ds)), group_size=3)
        with pytest.raises(ValueError, match="multiple"):
            FasterBatchSampler(ds, 6, group_size=4)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def _batch():
    # 3 groups of (positive, 2 negatives); per-user scores.
    scores = torch.tensor([2.0, 0.5, 1.0, -1.0, 0.0, -2.0, 0.3, 0.3, 1.5], requires_grad=True)
    target = torch.tensor([1.0, 0, 0, 1, 0, 0, 1, 0, 0])
    return scores, target


class TestPairedLosses:
    def test_bpr_equals_hand_written_per_user_bpr(self):
        scores, target = _batch()
        s = scores.detach().reshape(3, 3)
        expected = -F.logsigmoid(s[:, :1] - s[:, 1:]).mean()
        loss = BPRLoss(group_size=3)(scores, target)
        assert loss.item() == pytest.approx(expected.item())
        loss.backward()
        assert scores.grad is not None
        # Deterministic, unlike the unpaired adapter (random in-batch pairs).
        assert BPRLoss(group_size=3)(scores, target).item() == pytest.approx(loss.item())

    def test_per_row_values(self):
        scores, target = _batch()
        per_row = BPRLoss(reduction="none", group_size=3)(scores, target)
        s = scores.detach().reshape(3, 3)
        pairs = -F.logsigmoid(s[:, :1] - s[:, 1:])
        assert per_row.shape == (9,)
        np.testing.assert_allclose(per_row.detach().reshape(3, 3)[:, 1:], pairs, rtol=1e-6)
        np.testing.assert_allclose(per_row.detach().reshape(3, 3)[:, 0], pairs.mean(1), rtol=1e-6)

    def test_ranknet_and_lambdarank_pair_within_groups(self):
        scores, target = _batch()
        s = scores.detach().reshape(3, 3)
        assert RankNetLoss(sigma=2.0, group_size=3)(scores, target).item() == pytest.approx(
            (-F.logsigmoid(2.0 * (s[:, :1] - s[:, 1:]))).mean().item()
        )
        # LambdaRank: ranks within each group of 3; group 0 ranks the positive first.
        ranks = torch.tensor([[1, 3, 2], [2, 1, 3], [2, 3, 1]], dtype=torch.float)  # ties: argsort order
        dcg = 1 / torch.log2(ranks + 1)
        delta = (dcg[:, :1] - dcg[:, 1:]).abs()
        expected = (-delta * F.logsigmoid(s[:, :1] - s[:, 1:])).mean()
        assert LambdaRankLoss(group_size=3)(scores, target).item() == pytest.approx(expected.item(), rel=1e-5)

    def test_layout_errors_and_fallbacks(self):
        scores, target = _batch()
        with pytest.raises(ValueError, match="groups of 4"):
            BPRLoss(group_size=4)(scores[:6], target[:6])
        with pytest.raises(ValueError, match="one positive followed"):
            BPRLoss(group_size=3)(scores, target.flip(0))
        positives_only = BPRLoss(group_size=3)(scores[:3], torch.ones(3))  # test batches: BCE fallback
        assert torch.isfinite(positives_only)
        torch.manual_seed(0)
        unpaired = BPRLoss()(scores, target)
        assert torch.isfinite(unpaired)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

SYNTHETIC = dict(
    project="examples.synthetic.config.synthetic",
    recommender_module_class="examples.synthetic.model.SyntheticMF",
    recommender_extra_params={"n_factors": 16},
    epochs=4,
    batch_size=256,
    learning_rate=0.01,
    loss_function="bpr",
    negative_proportion=0.5,
    test_size=0.1,
    val_size=0.1,
    dataset_split_method="time",
    test_split_type="time",
    metrics=["loss"],
    early_stopping_patience=100,
    monitor_metric="val_ndcg@10",
    monitor_mode="max",
    device="cpu",
    seed=42,
    generator_workers=0,
)


@pytest.fixture
def env(tmp_path, monkeypatch):
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _train(**overrides):
    import luigi

    from mars_rec.simulation.training import SupervisedModelTraining

    luigi.task_register.Register.clear_instance_cache()
    task = SupervisedModelTraining(**{**SYNTHETIC, **overrides})
    luigi.build([task.requires()], local_scheduler=True, log_level="ERROR")
    task.run()
    return task


def _best_val_ndcg(task) -> float:
    from mars_rec.utils.files import get_metadata_path

    with open(get_metadata_path(task.task_dir)) as f:
        return float(json.load(f)["history"]["best_metrics"]["val_ndcg@10"])


def test_paired_bpr_trains_better_than_cross_user_pairs(env, caplog):
    from mars_rec.simulation.training import SupervisedModelTraining

    with caplog.at_level(logging.WARNING, logger="mars_rec.simulation.training"):
        unpaired = _train()
    assert "other users" in caplog.text
    paired = _train(negative_pairing="paired", negatives_per_positive=2)
    assert paired.train_dataset.group_size == 3
    assert _best_val_ndcg(paired) > _best_val_ndcg(unpaired)
    # ID-neutral at the defaults: the unpaired run keeps the pre-#66 task id.
    assert unpaired.task_id == SupervisedModelTraining(**SYNTHETIC, negative_pairing="random").task_id
    assert paired.task_id != unpaired.task_id


def test_paired_needs_a_negative_sampling_dataset(env):
    from mars_rec.simulation.training import SupervisedModelTraining

    task = SupervisedModelTraining(
        **{**SYNTHETIC, "project": "tests._fixtures.dummy_project.dummy_project_config", "negative_pairing": "paired"}
    )
    with pytest.raises(ValueError, match="negative-sampling dataset"):
        task._pairing_kwargs()
