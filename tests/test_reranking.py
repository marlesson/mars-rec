"""Re-ranking (issue #56): the Reranker interface, the built-in rerankers and their wiring."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from mars_rec.evaluation import RankingQueries, evaluate_rankings
from mars_rec.reranking import (
    ExposureControllerReranker,
    IdentityReranker,
    MMRReranker,
    RerankContext,
    Reranker,
    RerankQuery,
    load_reranker,
    rerank_queries,
    stream_order,
)


def _context(**attributes):
    n_items = max((len(v) for v in attributes.values()), default=10)
    return RerankContext(
        n_items=n_items,
        item_attributes={k: np.asarray(v, dtype=object) for k, v in attributes.items()},
        rng=np.random.default_rng(0),
    )


def _query(candidates, scores=None, timestamp=None, index=0):
    candidates = np.asarray(candidates, dtype=np.int64)
    scores = np.linspace(1.0, 0.0, len(candidates)) if scores is None else np.asarray(scores, dtype=np.float64)
    return RerankQuery(candidates=candidates, scores=scores, timestamp=timestamp, index=index)


# ---------------------------------------------------------------------------
# Built-in rerankers
# ---------------------------------------------------------------------------


class TestMMR:
    def test_lambda_one_keeps_model_order(self):
        rr = MMRReranker("genre", lambda_=1.0)
        rr.reset(_context(genre=["a"] * 6))
        np.testing.assert_array_equal(rr.rerank(_query([0, 1, 2, 3]), 3), [0, 1, 2])

    def test_categorical_diversity(self):
        # items 0,1,2 are genre a, 3 is genre b; low lambda puts b second.
        rr = MMRReranker("genre", lambda_=0.3)
        rr.reset(_context(genre=["a", "a", "a", "b"]))
        served = rr.rerank(_query([0, 1, 2, 3]), 2)
        np.testing.assert_array_equal(served, [0, 3])

    def test_vector_similarity_and_missing_values(self):
        vecs = [np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), None]
        rr = MMRReranker("emb", lambda_=0.4)
        rr.reset(_context(emb=vecs))
        sim = rr._similarity(np.array([0, 1, 2, 3]))
        np.testing.assert_allclose(sim[0], [1.0, 1.0, 0.0, 0.0])
        assert sim[3, 3] == 0.0  # no value: similar to nothing, itself included
        np.testing.assert_array_equal(rr.rerank(_query([0, 1, 2]), 2), [0, 2])

    def test_bad_lambda_and_missing_attribute(self):
        with pytest.raises(ValueError, match="lambda_"):
            MMRReranker("genre", lambda_=1.5)
        rr = MMRReranker("genre", lambda_=0.5)
        rr.reset(_context(other=["x"]))
        with pytest.raises(KeyError, match="required_item_columns"):
            rr.rerank(_query([0]), 1)


class TestExposureController:
    def test_moves_exposure_towards_uniform_over_the_stream(self):
        # The model always prefers group a (items 0-2) over group b (items 3-5).
        groups = ["a", "a", "a", "b", "b", "b"]
        queries = [_query([0, 1, 2, 3, 4, 5], index=i) for i in range(40)]

        def b_share(strength):
            rr = ExposureControllerReranker("group", strength=strength)
            served = rerank_queries(rr, queries, 3, _context(group=groups))
            return np.mean([np.isin(q.candidates[s], [3, 4, 5]).mean() for q, s in zip(queries, served)])

        assert b_share(0.0) == 0.0
        assert b_share(2.0) > 0.3
        rr = ExposureControllerReranker("group", strength=2.0)
        rerank_queries(rr, queries, 3, _context(group=groups))
        assert abs(rr.exposure_share[0] - 0.5) < 0.15

    def test_targets(self):
        ctx = _context(group=["a", "a", "a", "b", None])
        rr = ExposureControllerReranker("group", target="catalog")
        rr.reset(ctx)
        np.testing.assert_allclose(rr._target, [0.75, 0.25])
        rr = ExposureControllerReranker("group", target={"b": 3, "a": 1})
        rr.reset(ctx)
        np.testing.assert_allclose(rr._target, [0.25, 0.75])
        with pytest.raises(ValueError, match="target"):
            ExposureControllerReranker("group", target="nope").reset(ctx)
        with pytest.raises(ValueError, match="no item"):
            ExposureControllerReranker("group").reset(_context(group=[None, None]))

    def test_reset_forgets_state(self):
        ctx = _context(group=["a", "b"])
        rr = ExposureControllerReranker("group")
        rr.reset(ctx)
        rr.observe(np.array([0, 0, 0]))
        assert rr.exposure_share[0] == 1.0
        rr.reset(ctx)
        np.testing.assert_allclose(rr.exposure_share, [0.5, 0.5])


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


class _Recorder(Reranker):
    """Records the order it sees queries and the feedback it gets."""

    stateful = True

    def __init__(self, batch=False):
        self.batch = batch
        self.seen = []
        self.observed = []
        self.blocks = []
        self.resets = 0

    def reset(self, context):
        super().reset(context)
        self.resets += 1
        self.seen, self.observed, self.blocks = [], [], []

    def rerank(self, query, n):
        self.seen.append(query.index)
        return np.arange(min(n, len(query.candidates)))[::-1]

    def rerank_batch(self, queries, n):
        self.blocks.append([q.index for q in queries])
        return super().rerank_batch(queries, n)

    def observe(self, served_items):
        self.observed.append(list(served_items))


class TestReplay:
    def test_stream_order(self):
        np.testing.assert_array_equal(stream_order(3), [0, 1, 2])
        np.testing.assert_array_equal(stream_order(4, [3.0, 1.0, float("nan"), 1.0]), [1, 3, 0, 2])

    def test_stateful_sees_timestamp_order_and_gets_feedback(self):
        queries = [_query([10 + i, 20 + i], timestamp=t, index=i) for i, t in enumerate([5.0, 1.0, 3.0])]
        rr = _Recorder()
        served = rerank_queries(rr, queries, 2, _context())
        assert rr.seen == [1, 2, 0]
        assert rr.observed == [[21, 11], [22, 12], [20, 10]]
        np.testing.assert_array_equal(served[0], [1, 0])  # aligned with the input order

    def test_missing_timestamp_falls_back_to_query_order(self):
        queries = [_query([1, 2], timestamp=t, index=i) for i, t in enumerate([5.0, None, 3.0])]
        rr = _Recorder()
        rerank_queries(rr, queries, 2, _context())
        assert rr.seen == [0, 1, 2]

    def test_batch_blocks_with_remainder(self):
        queries = [_query([1, 2, 3], timestamp=float(10 - i), index=i) for i in range(5)]
        rr = _Recorder(batch=True)
        rerank_queries(rr, queries, 2, _context(), block_size=2)
        assert rr.blocks == [[4, 3], [2, 1], [0]]
        assert len(rr.observed) == 5

    def test_reset_per_call(self):
        rr = _Recorder()
        queries = [_query([1, 2], index=0)]
        rerank_queries(rr, queries, 1, _context())
        rerank_queries(rr, queries, 1, _context())
        assert rr.resets == 2 and rr.seen == [0]

    def test_invalid_positions(self):
        class Bad(Reranker):
            def __init__(self, positions):
                self.positions = positions

            def rerank(self, query, n):
                return self.positions

        with pytest.raises(ValueError, match="outside"):
            rerank_queries(Bad([5]), [_query([1, 2])], 1, _context())
        with pytest.raises(ValueError, match="twice"):
            rerank_queries(Bad([0, 0]), [_query([1, 2])], 2, _context())

    def test_load_reranker(self):
        rr = load_reranker("mars_rec.reranking.MMRReranker", {"similarity_column": "g", "lambda_": 0.2})
        assert isinstance(rr, MMRReranker) and rr.lambda_ == 0.2
        assert rr.describe() == {
            "class": "mars_rec.reranking.MMRReranker",
            "params": {"similarity_column": "g", "lambda_": 0.2},
        }
        with pytest.raises(TypeError, match="not a mars_rec.reranking.Reranker"):
            load_reranker("mars_rec.evaluation.RankingQueries")
        with pytest.raises(TypeError, match="invalid reranker params"):
            load_reranker("mars_rec.reranking.MMRReranker", {"nope": 1})
        with pytest.raises(ValueError, match="class path"):
            load_reranker(IdentityReranker(), {"x": 1})


# ---------------------------------------------------------------------------
# evaluate_rankings
# ---------------------------------------------------------------------------


def _random_problem(n_queries=60, n_items=40, seed=3):
    rng = np.random.default_rng(seed)
    queries = RankingQueries(
        positions=np.arange(n_queries),
        relevant=[rng.choice(n_items, size=3, replace=False) for _ in range(n_queries)],
        users=rng.integers(0, 20, size=n_queries),
        n_rows=n_queries,
        n_positive_rows=n_queries,
    )
    # Rounded scores: plenty of ties, so the tie-break matters.
    scores = [np.round(rng.random(n_items), 1) for _ in range(n_queries)]
    candidates = [np.arange(n_items) for _ in range(n_queries)]
    return queries, scores, candidates


class TestEvaluateRankings:
    def test_identity_reproduces_the_plain_metrics(self):
        queries, scores, candidates = _random_problem()
        plain = evaluate_rankings(queries, scores, candidates, ks=[5, 10], seed=7)
        for depth in (10, 25, 100):
            reranked = evaluate_rankings(
                queries, scores, candidates, ks=[5, 10], seed=7, reranker=IdentityReranker(), rerank_depth=depth
            )
            assert reranked.metrics == plain.metrics
            for a, b in zip(reranked.top_items, plain.top_items):
                np.testing.assert_array_equal(a, b)
        assert reranked.protocol["reranker"]["class"] == "mars_rec.reranking.IdentityReranker"
        assert reranked.protocol["reranker"]["depth"] == 100
        assert "reranker" not in plain.protocol

    def test_mmr_changes_the_lists_and_diversifies(self):
        queries, scores, candidates = _random_problem()
        genre = np.array(["a" if i < 20 else "b" for i in range(40)], dtype=object)
        ctx = RerankContext(n_items=40, item_attributes={"genre": genre})
        plain = evaluate_rankings(queries, scores, candidates, ks=[10], seed=7)
        mmr = evaluate_rankings(
            queries, scores, candidates, ks=[10], seed=7, reranker=MMRReranker("genre", 0.0), rerank_context=ctx
        )

        def mixed(lists):
            return np.mean([len(set(genre[items[:2]])) == 2 for items in lists])

        assert mixed(mmr.top_items) == 1.0
        assert mixed(mmr.top_items) > mixed(plain.top_items)
        assert all(len(items) == 10 for items in mmr.top_items)
        assert mmr.protocol["reranker"]["order"] == "independent"

    def test_stateful_order_recorded(self):
        queries, scores, candidates = _random_problem(n_queries=5)
        rr = _Recorder()
        result = evaluate_rankings(
            queries, scores, candidates, ks=[5], reranker=rr, timestamps=[4.0, 3.0, 2.0, 1.0, 0.0]
        )
        assert rr.seen == [4, 3, 2, 1, 0]
        assert result.protocol["reranker"]["order"] == "timestamp"
        with pytest.raises(ValueError, match="timestamps"):
            evaluate_rankings(queries, scores, candidates, reranker=rr, timestamps=[1.0])

    def test_group_exposure_metrics_measure_the_reranked_lists(self):
        from mars_rec.evaluation import ItemGroups

        queries, _, candidates = _random_problem()
        # The model prefers items 0-19 (group a) over 20-39 (group b).
        scores = [
            np.concatenate([np.full(20, 1.0), np.zeros(20)]) + 0.01 * np.arange(40)[::-1] for _ in queries.positions
        ]
        label = np.array(["a" if i < 20 else "b" for i in range(40)], dtype=object)
        groups = ItemGroups.from_assignment(group=(np.arange(40) >= 20).astype(int), labels=["a", "b"])
        ctx = RerankContext(n_items=40, item_attributes={"group": label})
        plain = evaluate_rankings(queries, scores, candidates, ks=[10], groups=groups)
        fair = evaluate_rankings(
            queries,
            scores,
            candidates,
            ks=[10],
            groups=groups,
            reranker=ExposureControllerReranker("group", strength=5.0),
            rerank_context=ctx,
        )
        assert plain.metrics["group_share_b@10"] == 0.0
        assert fair.metrics["group_share_b@10"] > 0.3
        assert fair.metrics["exposure_tv@10"] < plain.metrics["exposure_tv@10"]


# ---------------------------------------------------------------------------
# Training / CLI integration
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    import luigi

    from tests._fixtures.regression import build_training_task

    tmp = tmp_path_factory.mktemp("rerank")
    mp = pytest.MonkeyPatch()
    mp.setenv("MARS_TEST_DATASET_DIR", str(tmp / "ds"))
    mp.chdir(tmp)
    luigi.task_register.Register.clear_instance_cache()
    task = build_training_task(project="tests._fixtures.rerank_project.rerank_project_config", ranking_metrics=True)
    task.requires().run()
    task.run()
    yield task
    mp.undo()


class TestRunEvaluate:
    def test_identity_matches_the_training_metrics(self, trained):
        from mars_rec.simulation.training import run_evaluate
        from mars_rec.utils.files import get_eval_dir, get_metadata_path

        with open(get_metadata_path(trained.task_dir)) as f:
            before = json.load(f)
        results = run_evaluate(trained.task_dir, reranker="mars_rec.reranking.IdentityReranker")
        assert results["ranking_metrics"] == pytest.approx(before["ranking_metrics"])
        assert results["ranking_protocol"]["reranker"]["class"] == "mars_rec.reranking.IdentityReranker"
        assert os.path.isdir(get_eval_dir(trained.task_dir, "rerank-IdentityReranker"))
        with open(get_metadata_path(trained.task_dir)) as f:
            assert json.load(f) == before  # metadata.json keeps the model's own numbers

    def test_mmr_and_exposure_with_item_columns(self, trained):
        from mars_rec.simulation.training import run_evaluate

        mmr = run_evaluate(
            trained.task_dir,
            reranker="mars_rec.reranking.MMRReranker",
            reranker_params={"similarity_column": "item_vec", "lambda_": 0.3},
        )
        assert mmr["ranking_protocol"]["reranker"]["params"]["similarity_column"] == "item_vec"
        attrs = trained._item_attributes(["genre", "item_vec"])
        item_map = trained.index_mapping["item_id"]
        assert attrs["genre"][item_map["i0"]] == "a" and attrs["genre"][item_map["i11"]] == "b"
        np.testing.assert_allclose(attrs["item_vec"][item_map["i1"]], [0.0, 1.0])
        assert attrs["genre"][0] is None

        exposure = run_evaluate(
            trained.task_dir,
            reranker=ExposureControllerReranker("genre", strength=5.0),
            eval_name="fair",
        )
        assert exposure["ranking_protocol"]["reranker"]["order"] == "query order"

    def test_errors(self, trained):
        from mars_rec.simulation.training import run_evaluate

        with pytest.raises(ValueError, match="holds the model's own metrics"):
            run_evaluate(trained.task_dir, reranker="mars_rec.reranking.IdentityReranker", eval_name="test")
        with pytest.raises(ValueError, match="eval_split"):
            run_evaluate(trained.task_dir, reranker="mars_rec.reranking.IdentityReranker", eval_split="val")
        with pytest.raises(ValueError, match="needs ranking_metrics"):
            run_evaluate(trained.task_dir, reranker="mars_rec.reranking.IdentityReranker", ranking_metrics=False)
        with pytest.raises(ValueError, match="needs a reranker"):
            run_evaluate(trained.task_dir, reranker_params={"x": 1})
        with pytest.raises(ValueError, match="none of the split CSVs"):
            run_evaluate(
                trained.task_dir,
                reranker="mars_rec.reranking.MMRReranker",
                reranker_params={"similarity_column": "missing"},
            )

    def test_cli(self, trained):
        from click.testing import CliRunner

        from mars_rec.cli import cli

        runner = CliRunner()
        bad = runner.invoke(
            cli, ["evaluate", "--model-dir", trained.task_dir, "--reranker", "x.Y", "--reranker-params", "[1]"]
        )
        assert bad.exit_code != 0 and "JSON object" in bad.output
        res = runner.invoke(
            cli,
            [
                "evaluate",
                "--model-dir",
                trained.task_dir,
                "--reranker",
                "mars_rec.reranking.MMRReranker",
                "--reranker-params",
                '{"similarity_column": "genre", "lambda_": 0.5}',
                "--rerank-depth",
                "8",
                "--name",
                "mmr",
            ],
        )
        assert res.exit_code == 0, res.output
        from mars_rec.utils.files import get_eval_dir

        with open(os.path.join(get_eval_dir(trained.task_dir, "mmr"), "metrics.json")) as f:
            metrics = json.load(f)
        from mars_rec.evaluation import DEFAULT_KS

        assert metrics["ranking_protocol"]["reranker"]["depth"] == max(DEFAULT_KS)  # at least the largest cutoff


def test_rerank_predictions_for_inference():
    import pandas as pd

    from mars_rec.inference import _rerank_predictions

    indices = np.array([[3, 4, 5, 0], [5, 4, 3, 0]])
    scores = np.array([[0.9, 0.8, 0.7, -np.inf], [0.9, 0.8, 0.7, -np.inf]])
    rev_map = {3: "a", 4: "b", 5: "c"}

    class Reverse(Reranker):
        def rerank(self, query, n):
            return np.arange(len(query.candidates))[::-1][:n]

    out = _rerank_predictions(
        Reverse(), indices, scores, 2, rev_map, pd.DataFrame({"x": [1, 2]}), None, "unused", {"seed": 1}, None, {}
    )
    np.testing.assert_array_equal(out[0], [5, 4])
    np.testing.assert_array_equal(out[1], [3, 4])
    with pytest.raises(ValueError, match="ranks the catalogue"):
        _rerank_predictions(
            Reverse(), np.zeros((2, 1), dtype=int), np.zeros((2, 1)), 1, rev_map, pd.DataFrame(), None, "", {}, None, {}
        )
