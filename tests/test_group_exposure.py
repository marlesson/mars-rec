"""Item-group exposure fairness metrics (``compute_group_exposure_metrics``, issue #52), hand-computed."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from mars_rec.evaluation import (
    GROUP_EPS,
    ItemGroups,
    compute_group_exposure_metrics,
    evaluate_rankings,
    group_candidate_counts,
    is_group_metric,
    resolve_group_target,
)

# Items 0..5: group A = {0, 1, 2}, group B = {3, 4}, item 5 has no group.
GROUP = np.array([0, 0, 0, 1, 1, -1])


def _groups(**kwargs):
    return ItemGroups.from_assignment(group=GROUP, labels=["A", "B"], **kwargs)


def _metrics(ranked, relevant, groups=None, ks=(2,), **kwargs):
    return compute_group_exposure_metrics(ranked, relevant, groups or _groups(), ks=ks, **kwargs)


class TestItemGroups:
    def test_single_label(self):
        g = _groups()
        np.testing.assert_array_equal(g.membership, [[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 0]])
        np.testing.assert_allclose(g.target, [0.5, 0.5])

    def test_targets(self):
        np.testing.assert_allclose(_groups(target="catalog").target, [0.6, 0.4])
        np.testing.assert_allclose(_groups(target="catalog", catalog=np.array([0, 3, 4])).target, [1 / 3, 2 / 3])
        np.testing.assert_allclose(_groups(target=[3, 1]).target, [0.75, 0.25])
        np.testing.assert_allclose(_groups(target={"B": 1}).target, [0.0, 1.0])

    @pytest.mark.parametrize(
        "target, match",
        [
            ("zipf", "uniform"),
            ([1, 2, 3], "3 weights for 2 groups"),
            ({"C": 1}, "unknown group"),
            ([0, 0], "not all zero"),
        ],
    )
    def test_bad_targets(self, target, match):
        with pytest.raises(ValueError, match=match):
            _groups(target=target)

    def test_multi_label_and_errors(self):
        g = ItemGroups.from_assignment(membership=[[1, 1], [0, 1], [0, 0]], target="catalog")
        assert g.labels == ["0", "1"]
        np.testing.assert_allclose(g.target, [1 / 3, 2 / 3])
        with pytest.raises(ValueError, match="exactly one"):
            ItemGroups.from_assignment()
        with pytest.raises(ValueError, match="no group"):
            ItemGroups.from_assignment(group=[-1, -1])
        with pytest.raises(ValueError, match="position_weight"):
            _groups(position_weight="linear")

    def test_candidate_counts_reuse_shared_arrays(self):
        catalog = np.arange(6)
        counts = group_candidate_counts([catalog, catalog, np.array([3, 5])], _groups().membership)
        np.testing.assert_array_equal(counts, [[3, 2], [3, 2], [0, 1]])


class TestShares:
    # Two lists @2: [0, 3] and [1, 2] → exposure A = 3, B = 1 → x = (0.75, 0.25), w = (0.5, 0.5).
    RANKED = [np.array([0, 3]), np.array([1, 2])]
    RELEVANT = [np.array([3]), np.array([0])]

    def test_shares_and_divergences(self):
        m = _metrics(self.RANKED, self.RELEVANT)
        assert m["group_share_A@2"] == pytest.approx(0.75) and m["group_share_B@2"] == pytest.approx(0.25)
        assert m["exposure_tv@2"] == pytest.approx(0.25)
        assert m["exposure_kl@2"] == pytest.approx(0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25))
        mix = np.array([0.625, 0.375])
        js = 0.5 * (0.75 * math.log(0.75 / mix[0]) + 0.25 * math.log(0.25 / mix[1]))
        js += 0.5 * (0.5 * math.log(0.5 / mix[0]) + 0.5 * math.log(0.5 / mix[1]))
        assert m["exposure_js@2"] == pytest.approx(js / math.log(2))
        assert m["min_share_ratio@2"] == pytest.approx(0.5)

    def test_parity_gives_zero_divergence(self):
        m = _metrics([np.array([0, 3]), np.array([4, 1])], self.RELEVANT)
        assert m["exposure_tv@2"] == m["exposure_kl@2"] == pytest.approx(0)
        assert m["exposure_js@2"] == pytest.approx(0, abs=1e-12) and m["min_share_ratio@2"] == pytest.approx(1)

    def test_dcg_position_weight(self):
        # [0, 3]: A gets 1, B gets 1/log2(3); [1, 2]: A gets 1 + 1/log2(3).
        d = 1 / math.log2(3)
        m = _metrics(self.RANKED, self.RELEVANT, _groups(position_weight="dcg"))
        assert m["group_share_B@2"] == pytest.approx(d / (2 + 2 * d))

    def test_items_without_group_are_not_exposure(self):
        m = _metrics([np.array([5, 3])], [np.array([3])])
        assert m["group_share_A@2"] == 0 and m["group_share_B@2"] == 1
        assert m["exposure_kl@2"] == pytest.approx(0.5 * math.log(0.5 / GROUP_EPS) + 0.5 * math.log(0.5))

    def test_no_grouped_item_at_all_is_nan(self):
        m = _metrics([np.array([5])], [np.array([5])], ks=(1,))
        assert math.isnan(m["group_share_A@1"]) and math.isnan(m["exposure_tv@1"]) and math.isnan(m["ndkl@1"])

    def test_multi_label_counts_every_group(self):
        g = ItemGroups.from_assignment(membership=[[1, 1], [0, 1]], labels=["x", "y"])
        m = _metrics([np.array([0, 1])], [np.array([0])], g)
        assert m["group_share_x@2"] == pytest.approx(1 / 3) and m["group_share_y@2"] == pytest.approx(2 / 3)

    def test_empty_input(self):
        assert _metrics([], []) == {}


class TestPerListMetrics:
    def test_ndkl_and_skew(self):
        # One list [0, 3]: top-1 = (1, 0), top-2 = (0.5, 0.5); w = (0.5, 0.5).
        m = _metrics([np.array([0, 3])], [np.array([3])])
        z1, z2 = 1.0, 1 / math.log2(3)
        assert m["ndkl@2"] == pytest.approx(z1 * math.log(2) / (z1 + z2))
        assert m["min_skew@2"] == pytest.approx(0) and m["max_skew@2"] == pytest.approx(0)

    def test_skew_extremes_and_per_user_average(self):
        # List 1 only A: skew A = log(1/0.5), skew B = log(eps/0.5). List 2 balanced: 0 and 0.
        ranked = [np.array([0, 1]), np.array([0, 3]), np.array([1, 4])]
        users = np.array([7, 8, 8])
        m = _metrics(ranked, [np.array([0])] * 3, users=users)
        assert m["max_skew@2"] == pytest.approx(0.5 * math.log(2))  # user 7: log 2, user 8: 0
        assert m["min_skew@2"] == pytest.approx(0.5 * math.log(GROUP_EPS / 0.5))

    def test_groups_with_zero_target_are_skipped_by_skew(self):
        m = _metrics([np.array([0, 3])], [np.array([3])], _groups(target=[1, 0]))
        assert m["max_skew@2"] == pytest.approx(math.log(0.5)) == m["min_skew@2"]


class TestRates:
    def test_rsp(self):
        # Candidates: the full catalogue (A: 3 items, B: 2) for two lists → A: 6, B: 4.
        # Recommended @2: [0, 3], [1, 2] → A: 3, B: 1. P(rec | A) = 0.5, P(rec | B) = 0.25.
        catalog = np.arange(6)
        m = _metrics(TestShares.RANKED, TestShares.RELEVANT, candidates=[catalog, catalog])
        rates = np.array([0.5, 0.25])
        assert m["rsp@2"] == pytest.approx(rates.std() / rates.mean())

    def test_rsp_needs_candidates(self):
        assert "rsp@2" not in _metrics(TestShares.RANKED, TestShares.RELEVANT)

    def test_reo_and_group_recall(self):
        # Relevant: list 1 {3, 4} (B), list 2 {1} (A). Hits @2: list 1 has 3 → B 1/2; list 2 has 1 → A 1/1.
        m = _metrics(TestShares.RANKED, [np.array([3, 4]), np.array([1])])
        assert m["recall_gA@2"] == pytest.approx(1.0) and m["recall_gB@2"] == pytest.approx(0.5)
        assert m["recall_min@2"] == pytest.approx(0.5)
        assert m["reo@2"] == pytest.approx(np.std([1.0, 0.5]) / 0.75)

    def test_group_without_relevant_items_is_nan_not_an_error(self):
        m = _metrics(TestShares.RANKED, [np.array([0]), np.array([1])])
        assert m["recall_gA@2"] == pytest.approx(1.0) and math.isnan(m["recall_gB@2"])
        assert m["recall_min@2"] == pytest.approx(1.0)
        assert math.isnan(m["reo@2"])  # one group with relevant items: no spread to measure

    def test_empty_group(self):
        g = ItemGroups.from_assignment(group=np.array([0, 0, 2]), labels=["a", "empty", "c"])
        m = _metrics([np.array([0, 2])], [np.array([0, 2])], g, candidates=[np.arange(3)])
        assert m["group_share_empty@2"] == 0 and math.isnan(m["recall_gempty@2"])
        assert m["rsp@2"] == pytest.approx(np.std([0.5, 1.0]) / 0.75)  # the empty group has no candidates


class TestEvaluateRankings:
    def test_group_metrics_for_model_and_baseline(self):
        from mars_rec.evaluation import InteractionHistory, RankingQueries

        queries = RankingQueries(
            positions=np.arange(2), relevant=[np.array([3]), np.array([0])], users=np.array([0, 1]), n_rows=2
        )
        catalog = np.arange(6)
        scores = [np.array([5, 1, 1, 4, 1, 0.0]), np.array([1, 5, 4, 1, 1, 0.0])]
        history = InteractionHistory(seen={1: np.array([4])}, popularity=np.array([1, 1, 1, 9, 8, 0.0]), n_users=2)
        result = evaluate_rankings(queries, scores, [catalog, catalog], ks=(2,), history=history, groups=_groups())
        assert result.metrics["group_share_A@2"] == pytest.approx(0.75)  # [0, 3], [1, 2]
        # Seen item 4 is not a candidate of user 1: candidates A 3 + 3, B 2 + 1.
        rates = np.array([3 / 6, 1 / 3])
        assert result.metrics["rsp@2"] == pytest.approx(rates.std() / rates.mean())
        assert result.baseline_metrics["group_share_B@2"] == pytest.approx(0.75)  # [3, 4], [3, 0]
        assert "group_share_A@2" not in result.confidence_intervals

    def test_without_groups_nothing_changes(self):
        from mars_rec.evaluation import RankingQueries

        queries = RankingQueries(positions=np.arange(1), relevant=[np.array([1])], users=np.array([0]), n_rows=1)
        result = evaluate_rankings(queries, [np.array([0.1, 0.9, 0.5])], [np.arange(3)], ks=(2,))
        assert not any(k.startswith(("group_share", "exposure", "rsp", "reo")) for k in result.metrics)


def test_resolve_target_is_normalised():
    np.testing.assert_allclose(resolve_group_target([2, 2], np.ones((1, 2)), ["a", "b"]), [0.5, 0.5])


# ---------------------------------------------------------------------------
# Training integration
# ---------------------------------------------------------------------------


@pytest.fixture
def env(tmp_path, monkeypatch):
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    monkeypatch.setenv("MARS_TEST_DATASET_DIR", str(tmp_path / "ds"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _train(**overrides):
    import luigi

    from tests._fixtures.regression import build_training_task

    luigi.task_register.Register.clear_instance_cache()
    task = build_training_task(
        project="tests._fixtures.grouped_project.grouped_project_config", ranking_metrics=True, **overrides
    )
    task.requires().run()
    task.run()
    return task


def _ranking_metrics(task):
    import json

    from mars_rec.utils.files import get_metadata_path

    with open(get_metadata_path(task.task_dir)) as f:
        meta = json.load(f)
    return meta["ranking_metrics"], meta["ranking_baseline"]


class TestTraining:
    def test_single_label_column(self, env):
        from mars_rec.utils.files import get_eval_dir, get_eval_plot_path

        task = _train(ranking_item_group_column="item_group", ranking_group_target="catalog")
        model, baseline = _ranking_metrics(task)
        shares = [model[f"group_share_{g}@10"] for g in ("high", "low", "mid")]
        assert sum(shares) == pytest.approx(1.0)
        for name in ("exposure_tv@5", "exposure_js@10", "ndkl@20", "rsp@10", "reo@10", "recall_min@10"):
            assert name in model and name in baseline, name
        groups = task._ranking_item_groups()
        assert groups.labels == ["high", "low", "mid"]
        np.testing.assert_allclose(groups.target, [1 / 3] * 3)  # 4 items per group
        assert (groups.membership.sum(axis=1) <= 1).all()
        plots = get_eval_dir(task.task_dir)
        assert os.path.exists(get_eval_plot_path(plots, "group_exposure"))
        assert os.path.exists(get_eval_plot_path(plots, "ranking_metrics"))

    def test_multi_label_column_and_explicit_target(self, env):
        task = _train(ranking_item_group_column="item_tags", ranking_group_target='{"even": 1, "odd": 1}')
        groups = task._ranking_item_groups()
        assert groups.labels == ["even", "odd", "top"]
        np.testing.assert_allclose(groups.target, [0.5, 0.5, 0.0])
        assert groups.membership.sum(axis=1).max() == 2  # i0 and i2 are "even" and "top"
        model, _ = _ranking_metrics(task)
        assert "group_share_top@10" in model

    def test_unset_changes_nothing(self, env):
        from tests._fixtures.regression import build_training_task

        plain = build_training_task(project="tests._fixtures.grouped_project.grouped_project_config")
        assert (
            plain.task_id
            == build_training_task(
                project="tests._fixtures.grouped_project.grouped_project_config",
                ranking_item_group_column="",
                ranking_group_target="uniform",
                ranking_group_position_weight="uniform",
            ).task_id
        )
        assert (
            plain.task_id
            != build_training_task(
                project="tests._fixtures.grouped_project.grouped_project_config", ranking_item_group_column="item_group"
            ).task_id
        )
        model, _ = _ranking_metrics(_train())
        assert not any(is_group_metric(name) for name in model)

    def test_bad_settings(self, env):
        with pytest.raises(ValueError, match="not a column"):
            _train(ranking_item_group_column="genre")
        with pytest.raises(ValueError, match="JSON weights"):
            _train(ranking_item_group_column="item_group", ranking_group_target="zipf")
