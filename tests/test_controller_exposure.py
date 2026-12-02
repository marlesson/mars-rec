"""ExposureControllerReranker can track the exposure the evaluation reports (issue #79)."""

from __future__ import annotations

import numpy as np
import pytest

from mars_rec.evaluation import ItemGroups, RankingQueries, evaluate_rankings
from mars_rec.reranking import ExposureControllerReranker, RerankContext, RerankQuery

LABEL = np.array(["a"] * 10 + ["b"] * 10, dtype=object)


def _controller(**kwargs):
    reranker = ExposureControllerReranker("g", **kwargs)
    reranker.reset(RerankContext(n_items=20, item_attributes={"g": LABEL}, exposure_k=10, position_weight="uniform"))
    return reranker


class TestState:
    def test_default_counts_every_served_item_with_dcg_weights(self):
        reranker = _controller()
        reranker.observe(np.arange(20))  # top-10 all "a", ranks 11-20 all "b"
        dcg = 1.0 / np.log2(np.arange(20) + 2.0)
        np.testing.assert_allclose(reranker._exposure, [dcg[:10].sum(), dcg[10:].sum()])
        assert reranker.exposure_share[1] > 0.3  # sees "b" exposure the top-10 never had

    def test_aligned_with_the_evaluation(self):
        reranker = _controller(exposure_k="eval", position_weight="eval")
        reranker.observe(np.arange(20))
        np.testing.assert_allclose(reranker._exposure, [10.0, 0.0])  # what exposure_tv@10 sees
        np.testing.assert_allclose(reranker.exposure_share, [1.0, 0.0])

    def test_explicit_values(self):
        reranker = _controller(exposure_k=5, position_weight="dcg")
        reranker.observe(np.arange(20))
        np.testing.assert_allclose(reranker._exposure, [(1.0 / np.log2(np.arange(5) + 2.0)).sum(), 0.0])

    def test_relative_mode_scales_by_the_target(self):
        values = np.array(["a"] * 19 + ["b"], dtype=object)
        target = {"a": 0.95, "b": 0.05}
        context = RerankContext(n_items=20, item_attributes={"g": values})
        boosts = {}
        for mode in ("absolute", "relative"):
            reranker = ExposureControllerReranker("g", target=target, mode=mode)
            reranker.reset(context)
            reranker._exposure = np.array([1.0, 0.0])  # "b" never served
            boosts[mode] = reranker._boost(np.array([19]))[0]
        assert boosts["absolute"] == pytest.approx(0.05)
        assert boosts["relative"] == pytest.approx(1.0)  # (0.05 - 0) / 0.05

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"exposure_k": 0}, "exposure_k"),
            ({"exposure_k": "top"}, "exposure_k"),
            ({"position_weight": "log"}, "position_weight"),
            ({"mode": "probability"}, "mode"),
            ({"relative_eps": 0}, "relative_eps"),
        ],
    )
    def test_errors(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            ExposureControllerReranker("g", **kwargs)

    def test_described_in_the_protocol(self):
        params = ExposureControllerReranker("g", exposure_k="eval", mode="relative").describe()["params"]
        assert params["exposure_k"] == "eval" and params["mode"] == "relative" and params["position_weight"] is None


def _problem(n_queries=300, n_items=200, gap=0.5, seed=0):
    rng = np.random.default_rng(seed)
    queries = RankingQueries(
        positions=np.arange(n_queries),
        relevant=[rng.choice(n_items, size=3, replace=False) for _ in range(n_queries)],
        users=np.arange(n_queries),
        n_rows=n_queries,
        n_positive_rows=n_queries,
    )
    group = (np.arange(n_items) >= n_items // 2).astype(int)
    scores = [rng.random(n_items) + gap * (group == 0) for _ in range(n_queries)]  # the model prefers "a"
    label = np.array(["a", "b"], dtype=object)[group]
    groups = ItemGroups.from_assignment(group=group, labels=["a", "b"])
    context = RerankContext(n_items=n_items, item_attributes={"g": label}, exposure_k=10, position_weight="uniform")
    return queries, scores, [np.arange(n_items)] * n_queries, groups, context


def _tv(strength, **kwargs):
    queries, scores, candidates, groups, context = _problem()
    result = evaluate_rankings(
        queries,
        scores,
        candidates,
        ks=[5, 10, 20],
        groups=groups,
        seed=1,
        reranker=ExposureControllerReranker("g", strength=strength, **kwargs),
        rerank_context=context,
    )
    return result.metrics["exposure_tv@10"]


def test_aligned_controller_drives_exposure_tv_at_10():
    assert _tv(0.0) > 0.3  # the model alone over-exposes "a"
    assert _tv(20.0, exposure_k="eval", position_weight="eval") < 0.02


def test_default_numbers_unchanged():
    """Pinned with the controller before the new parameters: existing grids keep their numbers."""
    assert _tv(1.0) == pytest.approx(0.378)
    assert _tv(5.0) == pytest.approx(0.077)


def test_run_context_carries_the_evaluation_settings(tmp_path, monkeypatch):
    import luigi

    from tests._fixtures.regression import build_training_task

    monkeypatch.setenv("MARS_TEST_DATASET_DIR", str(tmp_path / "ds"))
    monkeypatch.chdir(tmp_path)
    luigi.task_register.Register.clear_instance_cache()
    task = build_training_task(
        project="tests._fixtures.rerank_project.rerank_project_config", ranking_group_position_weight="dcg"
    )
    task.requires().run()
    context = task._rerank_context(ExposureControllerReranker("genre"))
    assert context.exposure_k == 10 and context.position_weight == "dcg"
    query = RerankQuery(candidates=np.array([3, 4]), scores=np.array([1.0, 0.5]))
    reranker = ExposureControllerReranker("genre", exposure_k="eval", position_weight="eval")
    reranker.reset(context)
    assert reranker._k == 10 and reranker._weight == "dcg"
    assert len(reranker.rerank(query, 2)) == 2
