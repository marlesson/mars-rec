"""Unit tests for ``mars_rec.evaluation`` — every value is worked out by hand."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from mars_rec.evaluation import (
    InteractionHistory,
    build_ranking_queries,
    compute_ranking_metrics,
    compute_roc_auc,
    evaluate_rankings,
    paired_bootstrap_ci,
    positive_mask,
    rank_candidates,
    ranking_metric_names,
)


def _arr(*values):
    return np.asarray(values, dtype=np.int64)


# ---------------------------------------------------------------------------
# Accuracy metrics
# ---------------------------------------------------------------------------


class TestAccuracyMetrics:
    def test_single_relevant_at_rank_two(self):
        m = compute_ranking_metrics([_arr(10, 20, 30)], [_arr(20)], ks=[1, 3])
        assert m["hit_rate@1"] == 0.0
        assert m["hit_rate@3"] == 1.0
        assert m["precision@3"] == pytest.approx(1 / 3)
        assert m["recall@3"] == 1.0
        assert m["mrr@3"] == pytest.approx(0.5)
        assert m["ndcg@3"] == pytest.approx(1 / math.log2(3))
        assert m["map@3"] == pytest.approx(0.5)

    def test_multiple_relevant(self):
        # Relevant {1, 3, 9}; ranked 1 . 3 . . → hits at ranks 1 and 3.
        m = compute_ranking_metrics([_arr(1, 2, 3, 4, 5)], [_arr(1, 3, 9)], ks=[5])
        assert m["hit_rate@5"] == 1.0
        assert m["precision@5"] == pytest.approx(2 / 5)
        assert m["recall@5"] == pytest.approx(2 / 3)
        assert m["mrr@5"] == 1.0
        dcg = 1 + 1 / math.log2(4)
        idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
        assert m["ndcg@5"] == pytest.approx(dcg / idcg)
        # AP = (P@1 + P@3) / min(|R|, k) = (1 + 2/3) / 3
        assert m["map@5"] == pytest.approx((1 + 2 / 3) / 3)

    def test_map_differs_from_mrr_with_several_relevant(self):
        m = compute_ranking_metrics([_arr(1, 2, 3)], [_arr(2, 3)], ks=[3])
        assert m["mrr@3"] == pytest.approx(0.5)
        assert m["map@3"] == pytest.approx((1 / 2 + 2 / 3) / 2)

    def test_ideal_dcg_is_truncated_at_k(self):
        # More relevant items than k: a perfect top-2 still gets NDCG 1 and MAP 1.
        m = compute_ranking_metrics([_arr(1, 2)], [_arr(1, 2, 3, 4)], ks=[2])
        assert m["ndcg@2"] == pytest.approx(1.0)
        assert m["map@2"] == pytest.approx(1.0)
        assert m["recall@2"] == pytest.approx(0.5)

    def test_miss_is_zero(self):
        m = compute_ranking_metrics([_arr(1, 2)], [_arr(7)], ks=[2])
        assert all(m[f"{name}@2"] == 0.0 for name in ("ndcg", "hit_rate", "precision", "recall", "mrr", "map"))

    def test_short_list_counts_precision_over_k(self):
        m = compute_ranking_metrics([_arr(5)], [_arr(5)], ks=[4])
        assert m["precision@4"] == pytest.approx(0.25)
        assert m["hit_rate@4"] == 1.0

    def test_user_macro_average(self):
        # User 1 has two queries (hit, miss) → 0.5; user 2 one hit → 1.0. Mean = 0.75,
        # while the plain mean over queries would be 2/3.
        ranked = [_arr(1), _arr(2), _arr(3)]
        relevant = [_arr(1), _arr(9), _arr(3)]
        per_user = compute_ranking_metrics(ranked, relevant, ks=[1], users=np.array([1, 1, 2]))
        per_query = compute_ranking_metrics(ranked, relevant, ks=[1])
        assert per_user["hit_rate@1"] == pytest.approx(0.75)
        assert per_query["hit_rate@1"] == pytest.approx(2 / 3)

    def test_metrics_monotonic_in_k(self):
        rng = np.random.default_rng(0)
        ranked = [rng.permutation(50)[:20] for _ in range(30)]
        relevant = [rng.choice(50, size=3, replace=False) for _ in range(30)]
        m = compute_ranking_metrics(ranked, relevant, ks=[5, 10, 20])
        for name in ("hit_rate", "recall", "ndcg", "mrr", "coverage"):
            assert m[f"{name}@5"] <= m[f"{name}@10"] <= m[f"{name}@20"], name

    def test_empty_and_misaligned(self):
        assert compute_ranking_metrics([], [], ks=[5]) == {}
        with pytest.raises(ValueError):
            compute_ranking_metrics([_arr(1)], [], ks=[5])

    def test_metric_names_match_output(self):
        m = compute_ranking_metrics(
            [_arr(1, 2)], [_arr(1)], ks=[5, 10], item_popularity=np.ones(3), n_popularity_users=1
        )
        assert set(m) == set(ranking_metric_names([5, 10]))
        m = compute_ranking_metrics([_arr(1, 2)], [_arr(1)], ks=[5])
        assert set(m) == set(ranking_metric_names([5], with_popularity=False))


# ---------------------------------------------------------------------------
# Beyond-accuracy metrics
# ---------------------------------------------------------------------------


class TestBeyondAccuracy:
    def test_coverage(self):
        m = compute_ranking_metrics([_arr(1, 2), _arr(2, 3)], [_arr(1), _arr(1)], ks=[2], n_catalog_items=10)
        assert m["coverage@2"] == pytest.approx(3 / 10)

    def test_gini_even_vs_concentrated(self):
        even = compute_ranking_metrics([_arr(0), _arr(1)], [_arr(0), _arr(1)], ks=[1], n_catalog_items=2)
        concentrated = compute_ranking_metrics([_arr(0), _arr(0)], [_arr(0), _arr(0)], ks=[1], n_catalog_items=2)
        assert even["gini@1"] == pytest.approx(0.0)
        # Exposure [0, 2] over 2 items: G = (−1·0 + 1·2) / (2·2) = 0.5.
        assert concentrated["gini@1"] == pytest.approx(0.5)

    def test_popularity_and_novelty(self):
        popularity = np.array([0.0, 8.0, 2.0])
        m = compute_ranking_metrics([_arr(1, 2)], [_arr(1)], ks=[2], item_popularity=popularity, n_popularity_users=8)
        assert m["avg_popularity@2"] == pytest.approx(5.0)
        # -log2(8/8) = 0, -log2(2/8) = 2 → mean 1.
        assert m["novelty@2"] == pytest.approx(1.0)

    def test_novelty_of_unseen_item_is_bounded(self):
        m = compute_ranking_metrics([_arr(0)], [_arr(0)], ks=[1], item_popularity=np.zeros(1), n_popularity_users=4)
        assert m["novelty@1"] == pytest.approx(2.0)  # popularity floored at 1 → -log2(1/4)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


class TestRankCandidates:
    def test_descending_order(self):
        items, scores = rank_candidates(np.array([0.1, 0.9, 0.5]), _arr(7, 8, 9), k=2, rng=np.random.default_rng(0))
        assert items.tolist() == [8, 9]
        assert scores.tolist() == [0.9, 0.5]

    def test_ties_are_not_broken_by_candidate_order(self):
        """A constant model must not get hits from where the item sits in the list."""
        firsts = {
            int(rank_candidates(np.zeros(4), _arr(1, 2, 3, 4), k=1, rng=np.random.default_rng(seed))[0][0])
            for seed in range(40)
        }
        assert firsts == {1, 2, 3, 4}

    def test_ties_are_deterministic_for_a_seed(self):
        a = rank_candidates(np.zeros(5), _arr(1, 2, 3, 4, 5), k=5, rng=np.random.default_rng(3))[0]
        b = rank_candidates(np.zeros(5), _arr(1, 2, 3, 4, 5), k=5, rng=np.random.default_rng(3))[0]
        assert a.tolist() == b.tolist()

    def test_nan_ranks_last(self):
        items, _ = rank_candidates(np.array([np.nan, 0.1]), _arr(1, 2), k=2, rng=np.random.default_rng(0))
        assert items.tolist() == [2, 1]

    def test_empty(self):
        items, scores = rank_candidates(np.array([]), _arr(), k=3, rng=np.random.default_rng(0))
        assert len(items) == len(scores) == 0


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


class TestBuildQueries:
    def _df(self):
        return pd.DataFrame(
            {
                "user": [3, 3, 3, 4, 4],
                "item": [10, 11, 12, 10, 13],
                "label": [1.0, 0.0, 1.0, 1.0, 1.0],
                "hist": [[1], [1], [1], [5], [6]],
            }
        )

    def test_positive_mask(self):
        df = self._df()
        assert positive_mask(df, "item", "label").tolist() == [True, False, True, True, True]
        # Item-valued target: every row is ground truth.
        assert positive_mask(df, "item", "item").all()

    def test_groups_rows_with_the_same_context(self):
        q = build_ranking_queries(self._df(), "user", "item", "label")
        assert len(q) == 2
        assert q.users.tolist() == [3, 4]
        assert [r.tolist() for r in q.relevant] == [[10, 12], [10, 13]]
        assert q.n_rows == 5 and q.n_positive_rows == 4

    def test_context_columns_split_queries(self):
        """A per-row history (sequential models) makes every positive row its own query."""
        q = build_ranking_queries(self._df(), "user", "item", "label", context_columns=["hist"])
        assert [r.tolist() for r in q.relevant] == [[10, 12], [10], [13]]
        assert q.positions.tolist() == [0, 3, 4]

    def test_negative_rows_are_not_ground_truth(self):
        q = build_ranking_queries(self._df(), "user", "item", "label")
        assert 11 not in np.concatenate(q.relevant)

    def test_no_positive_rows(self):
        df = self._df().assign(label=0.0)
        assert len(build_ranking_queries(df, "user", "item", "label")) == 0

    def test_sample(self):
        q = build_ranking_queries(self._df(), "user", "item", "label", context_columns=["hist"])
        assert len(q.sample(None)) == 3
        assert len(q.sample(2, seed=1)) == 2
        assert q.sample(2, seed=1).positions.tolist() == q.sample(2, seed=1).positions.tolist()


# ---------------------------------------------------------------------------
# History + end-to-end
# ---------------------------------------------------------------------------


class TestInteractionHistory:
    def test_seen_and_popularity(self):
        h = InteractionHistory.from_interactions(
            users=_arr(3, 3, 4, 4, 4),
            items=_arr(10, 11, 10, 10, 12),
            positive=np.array([True, False, True, True, False]),
            n_items=13,
        )
        assert h.seen[3].tolist() == [10, 11]
        assert h.seen[4].tolist() == [10, 12]
        # Item 10: two distinct users with a positive; the duplicate (4, 10) counts once.
        assert h.popularity[10] == 2 and h.popularity[11] == 0 and h.popularity[12] == 0
        assert h.n_users == 2


class TestEvaluateRankings:
    def _queries(self):
        df = pd.DataFrame({"user": [3, 4], "item": [12, 11], "label": [1.0, 1.0]})
        return build_ranking_queries(df, "user", "item", "label")

    def test_seen_items_are_excluded_from_candidates(self):
        catalog = _arr(10, 11, 12)
        # The model loves item 10, which user 3 already saw: it must not take the top slot.
        scores = [np.array([0.9, 0.1, 0.5]), np.array([0.9, 0.5, 0.1])]
        history = InteractionHistory.from_interactions(_arr(3), _arr(10), np.array([True]), n_items=13)
        result = evaluate_rankings(
            self._queries(), scores, [catalog, catalog], ks=[1], history=history, n_catalog_items=3
        )
        assert result.top_items[0].tolist() == [12]
        assert result.top_items[1].tolist() == [10]
        assert result.metrics["hit_rate@1"] == pytest.approx(0.5)
        assert result.n_candidates.tolist() == [2, 3]

    def test_relevant_item_seen_in_training_is_dropped(self):
        catalog = _arr(10, 11, 12)
        history = InteractionHistory.from_interactions(_arr(3), _arr(12), np.array([True]), n_items=13)
        scores = [np.zeros(3), np.array([0.0, 1.0, 0.0])]
        result = evaluate_rankings(self._queries(), scores, [catalog, catalog], ks=[1], history=history)
        assert result.protocol["n_relevant_seen_dropped"] == 1
        assert result.protocol["n_queries"] == 1 and result.protocol["n_queries_dropped"] == 1
        assert result.metrics["hit_rate@1"] == 1.0

    def test_popularity_baseline(self):
        catalog = _arr(10, 11, 12)
        # Item 12 is the most popular; user 3's relevant item is 12.
        history = InteractionHistory.from_interactions(
            _arr(7, 8, 9), _arr(12, 12, 11), np.array([True, True, True]), n_items=13
        )
        scores = [np.zeros(3), np.zeros(3)]
        result = evaluate_rankings(self._queries(), scores, [catalog, catalog], ks=[1], history=history)
        assert result.baseline_metrics["hit_rate@1"] == pytest.approx(0.5)
        assert "avg_popularity@1" in result.metrics

    def test_without_history(self):
        catalog = _arr(10, 11, 12)
        scores = [np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])]
        result = evaluate_rankings(self._queries(), scores, [catalog, catalog], ks=[1, 2], n_catalog_items=3)
        assert result.metrics["ndcg@1"] == 1.0
        assert result.baseline_metrics == {}
        assert "novelty@1" not in result.metrics
        assert result.protocol["exclude_seen"] is False
        assert result.protocol["candidates"] == "full_catalog"

    def test_accepts_torch_scores(self):
        torch = pytest.importorskip("torch")
        catalog = _arr(10, 11, 12)
        scores = [torch.tensor([0.0, 0.0, 1.0]), torch.tensor([0.0, 1.0, 0.0])]
        result = evaluate_rankings(self._queries(), scores, [catalog, catalog], ks=[1])
        assert result.metrics["hit_rate@1"] == 1.0

    def test_misaligned_inputs_raise(self):
        with pytest.raises(ValueError):
            evaluate_rankings(self._queries(), [np.zeros(3)], [_arr(1, 2, 3)], ks=[1])


# ---------------------------------------------------------------------------
# Per-user values, confidence intervals, score samples
# ---------------------------------------------------------------------------


class TestPerUserValues:
    def test_metric_is_the_mean_of_its_per_user_values(self):
        # User 1 has two queries (hit, miss) -> 0.5; user 2 one hit -> 1.0.
        ranked = [_arr(1, 2), _arr(3, 4), _arr(5, 6)]
        relevant = [_arr(1), _arr(9), _arr(5)]
        per_user = {}
        metrics = compute_ranking_metrics(ranked, relevant, ks=[1], users=np.array([1, 1, 2]), per_user=per_user)
        assert per_user["hit_rate@1"].tolist() == [0.5, 1.0]
        assert metrics["hit_rate@1"] == pytest.approx(0.75)
        assert "coverage@1" not in per_user and "gini@1" not in per_user  # list-level, not per user
        for name, values in per_user.items():
            assert metrics[name] == pytest.approx(values.mean())


class TestPairedBootstrap:
    def test_interval_brackets_the_mean_and_is_reproducible(self):
        rng = np.random.default_rng(0)
        model = {"ndcg@10": rng.random(300)}
        a = paired_bootstrap_ci(model, n_resamples=500, seed=1)
        assert a == paired_bootstrap_ci(model, n_resamples=500, seed=1)
        lo, hi = a["ndcg@10"]["model"]
        assert lo < model["ndcg@10"].mean() < hi
        assert set(a["ndcg@10"]) == {"model"}

    def test_pairing_cancels_what_both_share(self):
        # Huge spread between users, but the model is always 0.01 above the baseline:
        # a paired interval of the difference is exactly [0.01, 0.01].
        base = np.random.default_rng(0).random(200) * 10 + 1
        out = paired_bootstrap_ci({"m@1": base + 0.01}, {"m@1": base}, n_resamples=200)["m@1"]
        assert out["difference"] == pytest.approx([0.01, 0.01])
        assert out["model"][1] - out["model"][0] > 0.5  # each interval alone is wide
        assert out["relative_difference"][0] > 0

    def test_relative_difference_needs_a_positive_baseline(self):
        out = paired_bootstrap_ci({"m@1": np.ones(50)}, {"m@1": np.zeros(50)}, n_resamples=50)["m@1"]
        assert "difference" in out and "relative_difference" not in out

    def test_too_few_users_or_no_resamples(self):
        assert paired_bootstrap_ci({"m@1": np.ones(1)}) == {}
        assert paired_bootstrap_ci({"m@1": np.ones(10)}, n_resamples=0) == {}


class TestEvaluateRankingsExtras:
    def _setup(self):
        df = pd.DataFrame({"user": [3, 4, 5], "item": [12, 11, 10], "label": [1.0, 1.0, 1.0]})
        queries = build_ranking_queries(df, "user", "item", "label")
        catalog = _arr(10, 11, 12)
        scores = [np.array([0.1, 0.2, 0.9]), np.array([0.3, 0.8, 0.1]), np.array([0.5, 0.6, 0.7])]
        history = InteractionHistory.from_interactions(
            _arr(7, 8, 9), _arr(12, 12, 11), np.array([True, True, True]), n_items=13
        )
        return queries, scores, [catalog] * 3, history

    def test_bootstrap_adds_intervals_without_changing_the_ranking(self):
        queries, scores, candidates, history = self._setup()
        plain = evaluate_rankings(queries, scores, candidates, ks=[1, 2], history=history)
        boot = evaluate_rankings(queries, scores, candidates, ks=[1, 2], history=history, n_bootstrap=100)
        assert plain.confidence_intervals == {} and "confidence_intervals" not in plain.protocol
        assert [t.tolist() for t in boot.top_items] == [t.tolist() for t in plain.top_items]
        assert boot.metrics == plain.metrics
        assert set(boot.confidence_intervals["ndcg@1"]) >= {"model", "baseline", "difference"}
        assert "coverage@1" not in boot.confidence_intervals
        assert "100 resamples" in boot.protocol["confidence_intervals"]

    def test_scores_are_split_into_relevant_and_other_candidates(self):
        queries, scores, candidates, history = self._setup()
        result = evaluate_rankings(queries, scores, candidates, ks=[1], history=history)
        # Query items 12, 11, 10 are at positions 2, 1, 0 of the catalog.
        assert sorted(result.relevant_scores.tolist()) == [0.5, 0.8, 0.9]
        assert sorted(result.other_scores.tolist()) == [0.1, 0.1, 0.2, 0.3, 0.6, 0.7]

    def test_other_scores_are_capped(self):
        queries, scores, candidates, history = self._setup()
        result = evaluate_rankings(queries, scores, candidates, ks=[1], history=history, score_sample_size=2)
        assert len(result.other_scores) == 2
        assert len(result.relevant_scores) == 3  # never sampled


# ---------------------------------------------------------------------------
# ROC-AUC
# ---------------------------------------------------------------------------


class TestComputeRocAuc:
    def test_negative_logits_keep_their_order(self):
        """Raw logits (bpr / ranknet / lambdarank) are mostly < 0. Clipping them
        to [0, 1] used to tie them all at 0 and lower the AUC."""
        y_true = _arr(0, 0, 1, 1)
        assert compute_roc_auc(np.array([-3.0, -1.0, -0.5, 2.0]), y_true) == {"roc_auc": pytest.approx(1.0)}

    def test_large_logits_do_not_saturate(self):
        """sigmoid(20) == sigmoid(30) == 1.0 in float32; raw scores stay ordered."""
        y_true = _arr(0, 1)
        assert compute_roc_auc(np.array([20.0, 30.0], dtype=np.float32), y_true) == {"roc_auc": 1.0}

    def test_scores_above_one_keep_their_order(self):
        """MSE-style outputs can exceed 1; clipping tied them all at 1 (AUC 0.5)."""
        y_true = _arr(0, 1, 0, 1)
        assert compute_roc_auc(np.array([1.5, 4.0, 3.5, 3.0]), y_true) == {"roc_auc": pytest.approx(0.75)}

    def test_column_vector_is_binary(self):
        y_true = _arr(0, 1, 0, 1)
        scores = np.array([[0.1], [0.9], [0.2], [0.8]])
        assert compute_roc_auc(scores, y_true) == {"roc_auc": pytest.approx(1.0)}

    def test_accepts_tensors(self):
        torch = pytest.importorskip("torch")
        assert compute_roc_auc(torch.tensor([0.2, 0.9]), torch.tensor([0, 1])) == {"roc_auc": 1.0}

    def test_multiclass_ovr_on_present_classes(self):
        y_true = _arr(0, 1, 2, 0, 1, 2)
        logits = np.full((6, 5), -10.0)
        logits[np.arange(6), y_true] = 10.0
        assert compute_roc_auc(logits, y_true) == {"roc_auc_ovr": pytest.approx(1.0)}

    def test_single_class_is_undefined(self):
        assert compute_roc_auc(np.array([0.2, 0.8]), _arr(1, 1)) == {}

    def test_failure_is_logged_not_raised(self):
        # Class index 7 is out of range for 3 logit columns.
        assert compute_roc_auc(np.zeros((2, 3)), _arr(0, 7)) == {}
