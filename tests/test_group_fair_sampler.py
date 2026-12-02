"""Training feedback for negative samplers and the group-fair adaptive sampler (FairNeg, issue #55)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from mars_rec.data import dataset as D
from mars_rec.data.negative_sampling import GroupFairNegativeSampler, MixtureNegativeSampler, UniformNegativeSampler
from tests._fixtures import negative_sampler_cases as C


def _dataset(**kwargs):
    params = {"group_column": "item_group", "beta": 1.0, **kwargs}
    return D.InteractionsWithGroupFairNegativeSamplingDataset(
        C._df(), None, C._config(), C._index_mapping(), negative_proportion=0.5, **params
    )


def _group(ds, label):
    return ds.sampler.group_labels.index(label)


class TestGroupDistribution:
    def test_starts_uniform_over_groups(self):
        s = _dataset().sampler
        assert s.group_labels == ["g0", "g1", "g2", "<none>"]
        # Item 6 never appears in the interactions: it has no group and joins "<none>".
        np.testing.assert_array_equal(s.group_sizes, [3, 4, 4, 1])
        assert s.item_group[6] == 3
        np.testing.assert_allclose(s.group_probs, [0.25] * 4)

    def test_higher_loss_group_is_sampled_less(self):
        ds = _dataset(alpha=0.5, gamma=0.5)
        s = ds.sampler
        items = np.array(C.ITEMS)
        loss = np.where(items % 3 == 0, 2.0, 0.5)  # group g0 is served worst
        for _ in range(5):
            s.observe(items, loss, np.zeros(len(items), dtype=bool))
        g0, g1, g2 = (_group(ds, g) for g in ("g0", "g1", "g2"))
        assert s.group_probs[g0] < s.group_probs[g1] == pytest.approx(s.group_probs[g2])
        assert s.group_probs.sum() == pytest.approx(1.0)
        assert s.group_loss[g0] == pytest.approx(2.0) and s.group_loss[g1] == pytest.approx(0.5)

    def test_negative_rows_do_not_count(self):
        s = _dataset().sampler
        items = np.array(C.ITEMS)
        s.observe(items, np.where(items % 3 == 0, 5.0, 0.0), np.ones(len(items), dtype=bool))
        np.testing.assert_allclose(s.group_probs, [0.25] * 4)
        assert not s._loss_seen.any()

    def test_update_every_and_floor(self):
        s = _dataset(alpha=10.0, update_every=2, min_prob=0.01).sampler
        items = np.array(C.ITEMS)
        loss = np.where(items % 3 == 0, 10.0, 0.0)
        s.observe(items, loss, np.zeros(len(items), dtype=bool))
        np.testing.assert_allclose(s.group_probs, [0.25] * 4)  # no update after 1 step
        s.observe(items, loss, np.zeros(len(items), dtype=bool))
        # The huge step pushes g0 to the floor (min_prob before renormalising), never to 0.
        assert s.group_probs[0] == s.group_probs.min() > 0
        assert s.group_probs[0] < 0.01

    def test_fair_weight_divides_by_group_size(self):
        s = _dataset().sampler
        items = np.array(C.ITEMS)
        weights = s.item_fair_weight(items)
        sizes = s.group_sizes[s.item_group[items]]
        np.testing.assert_allclose(weights * (sizes + 1), s.group_probs[s.item_group[items]])


class TestSampling:
    def test_never_draws_reserved_slots_or_the_positive(self):
        ds = _dataset(beta=0.5)
        ds.set_model(C._Scorer())
        np.random.seed(0)
        n = len(ds)
        for _ in range(20):
            (users, items), labels = ds[list(range(n))]
            negatives = items[labels == 0]
            assert negatives.min() >= 3 and set(negatives) <= set(C.ITEMS)

    def test_all_mass_on_one_group_still_samples(self):
        """A group holding all the probability (#14): draws stay finite and valid."""
        ds = _dataset()
        s = ds.sampler
        s.group_probs = np.array([1.0, 0.0, 0.0, 0.0])
        np.random.seed(1)
        picks = s.sample(list(range(40)), np.full(40, C.ITEMS[0]), [])
        assert set(picks) <= set(C.ITEMS) and (s.item_group[picks] == 0).mean() > 0.9

    def test_draws_follow_the_group_distribution(self):
        ds = _dataset(corpus_size=64)
        s = ds.sampler
        s.group_probs = np.array([0.8, 0.1, 0.1, 0.0])  # 0.8 for g0 (3 items)
        np.random.seed(2)
        picks = s.sample(list(range(3000)), np.full(3000, 2), [])
        share = np.bincount(s.item_group[picks], minlength=4) / len(picks)
        assert share[0] == pytest.approx(0.8, abs=0.05)

    def test_hard_part_prefers_high_scores(self):
        class ItemScore(nn.Module):
            def forward(self, user_id, item_id):
                return item_id.float() * 10.0

        ds = _dataset(beta=0.0, corpus_size=8)
        ds.set_model(ItemScore())
        np.random.seed(3)
        (_, items), labels = ds[list(range(C.N_ROWS, len(ds)))]
        assert np.mean(items) > np.mean(C.ITEMS) + 2

    def test_beta_one_does_not_need_the_model(self):
        assert not _dataset(beta=1.0).needs_model and _dataset(beta=0.5).needs_model

    @pytest.mark.parametrize(
        "kwargs, match",
        [({"group_column": "genre"}, "not a column"), ({"beta": 2.0}, "beta"), ({"corpus_size": 0}, "corpus_size")],
    )
    def test_bad_arguments(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            _dataset(**kwargs)


def test_mixture_forwards_feedback():
    fair = GroupFairNegativeSampler("item_group", beta=1.0, alpha=0.5)
    ds = D.InteractionsWithNegativeSamplingDataset(
        C._df(),
        None,
        C._config(),
        C._index_mapping(),
        negative_proportion=0.5,
        sampler=MixtureNegativeSampler([(UniformNegativeSampler(), 0.5), (fair, 0.5)]),
    )
    assert ds.wants_feedback
    items = np.array(C.ITEMS)
    ds.observe(items, np.where(items % 3 == 0, 3.0, 0.0), np.zeros(len(items), dtype=bool))
    ds.observe(items, np.where(items % 3 == 0, 3.0, 0.0), np.zeros(len(items), dtype=bool))
    probs = ds.sampler.components[1].group_probs
    assert probs[0] < probs[1]
    assert not D.InteractionsWithNegativeItemGenerationDataset(
        C._df(), None, C._config(), C._index_mapping()
    ).wants_feedback


# ---------------------------------------------------------------------------
# Lightning: per-row loss, feedback callback
# ---------------------------------------------------------------------------


def test_per_row_loss_is_computed_once_with_the_same_value():
    from mars_rec.torch.lightning_module import RecommenderLightningModule

    module = nn.Linear(1, 1)
    loss_fn = nn.BCEWithLogitsLoss()
    lit = RecommenderLightningModule(module, torch.optim.SGD(module.parameters(), lr=0.1), loss_fn, [], "bce_logits")
    preds, target = torch.tensor([0.5, -1.0, 2.0]), torch.tensor([1.0, 0.0, 0.0])
    expected = loss_fn(preds, target)
    lit.keep_per_row_loss = True
    loss = lit._loss_keeping_rows(preds, target)
    assert torch.equal(loss, expected) and loss_fn.reduction == "mean"
    torch.testing.assert_close(lit.last_per_row_loss, nn.BCEWithLogitsLoss(reduction="none")(preds, target))


def test_pairwise_loss_gives_no_per_row_values():
    from mars_rec.torch.lightning_module import RecommenderLightningModule
    from mars_rec.torch.loss import BPRLoss

    module = nn.Linear(1, 1)
    lit = RecommenderLightningModule(module, torch.optim.SGD(module.parameters(), lr=0.1), BPRLoss(), [], "bpr")
    preds, target = torch.tensor([0.5, -1.0, 2.0, 0.1]), torch.tensor([1.0, 0.0, 1.0, 0.0])
    lit.keep_per_row_loss = True
    torch.manual_seed(0)
    kept = lit._loss_keeping_rows(preds, target)
    torch.manual_seed(0)
    assert torch.equal(kept, BPRLoss()(preds, target))
    assert lit.last_per_row_loss is None


@pytest.fixture
def env(tmp_path, monkeypatch):
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    monkeypatch.setenv("MARS_TEST_DATASET_DIR", str(tmp_path / "ds"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _task(**overrides):
    import luigi

    from tests._fixtures.regression import build_training_task

    luigi.task_register.Register.clear_instance_cache()
    task = build_training_task(project="tests._fixtures.fairneg_project.fairneg_project_config", **overrides)
    task.requires().run()
    return task


def test_training_sends_every_step_to_the_sampler(env, monkeypatch):
    calls = []
    original = GroupFairNegativeSampler.observe

    def spy(self, item_idx, per_row_loss, is_negative):
        calls.append((len(item_idx), len(per_row_loss), int(is_negative.sum())))
        original(self, item_idx, per_row_loss, is_negative)

    monkeypatch.setattr(GroupFairNegativeSampler, "observe", spy)
    task = _task(epochs=2, negative_proportion=0.5)
    n_batches = -(-len(task.train_dataset) // task.batch_size)
    task.run()
    assert len(calls) == 2 * n_batches
    assert all(n_items == n_loss for n_items, n_loss, _ in calls)
    assert sum(neg for _, _, neg in calls) > 0


def test_workers_are_refused(env):
    task = _task(generator_workers=2)
    with pytest.raises(ValueError, match="generator_workers=0"):
        task._get_callbacks()
