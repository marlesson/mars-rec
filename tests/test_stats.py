"""Paired significance tests (``mars_rec.stats``) and ``mars-rec compare``."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.stats import (
    EXACT_PERMUTATION_MAX_USERS,
    bootstrap_ci,
    holm,
    paired_bootstrap,
    paired_permutation,
    per_user_means,
)

TESTS = [paired_bootstrap, paired_permutation]


@pytest.fixture
def values():
    return np.random.default_rng(0).uniform(size=200)


class TestPairedTests:
    @pytest.mark.parametrize("test", TESTS)
    def test_identical_runs(self, test, values):
        r = test(values, values.copy(), n_resamples=500)
        assert r.difference == 0 and r.p_value == 1.0
        assert r.ci_low == 0 and r.ci_high == 0
        assert r.mean_a == r.mean_b == pytest.approx(values.mean())

    @pytest.mark.parametrize("test", TESTS)
    def test_constant_shift_is_significant(self, test, values):
        r = test(values, values + 0.05, n_resamples=999)
        assert r.difference == pytest.approx(0.05)
        assert r.ci_low > 0 and r.ci_high > 0
        assert r.p_value == pytest.approx(1 / 1000)  # no resample as extreme
        assert r.relative_difference == pytest.approx(0.05 / values.mean())

    @pytest.mark.parametrize("test", TESTS)
    def test_negative_shift(self, test, values):
        r = test(values, values - 0.05 + np.random.default_rng(1).normal(scale=0.01, size=len(values)))
        assert r.ci_high < 0 and r.p_value < 0.01

    @pytest.mark.parametrize("test", TESTS)
    def test_noise_only_is_not_significant(self, test, values):
        noise = np.random.default_rng(2).normal(scale=0.1, size=len(values))
        r = test(values, values + noise - noise.mean(), n_resamples=2000)
        assert r.ci_low < 0 < r.ci_high and r.p_value > 0.5

    @pytest.mark.parametrize("test", TESTS)
    def test_deterministic_given_seed(self, test, values):
        b = values + np.random.default_rng(3).normal(scale=0.2, size=len(values))
        assert test(values, b, seed=7) == test(values, b, seed=7)
        assert test(values, b, seed=7).ci_low != test(values, b, seed=8).ci_low

    def test_global_random_state_untouched(self, values):
        np.random.seed(5)
        state = np.random.get_state()[1].copy()
        paired_bootstrap(values, values + 0.1, n_resamples=100)
        paired_permutation(values, values + 0.1, n_resamples=100)
        assert np.array_equal(np.random.get_state()[1], state)

    def test_exact_permutation_known_answer(self):
        # d = [1, 2, 3]: |mean| >= 2 only for all-plus and all-minus: 2 of the 8 sign assignments.
        r = paired_permutation([0, 0, 0], [1, 2, 3])
        assert r.p_value == pytest.approx(0.25) and r.n_resamples == 8

    def test_exact_permutation_used_for_small_samples(self):
        n = EXACT_PERMUTATION_MAX_USERS
        assert paired_permutation(np.zeros(n), np.arange(n) + 1.0).n_resamples == 2**n
        assert paired_permutation(np.zeros(n + 1), np.arange(n + 1) + 1.0, n_resamples=50).n_resamples == 50

    def test_bootstrap_ci_brackets_the_mean(self, values):
        lo, hi = bootstrap_ci(values, n_resamples=2000, level=0.95)
        assert lo < values.mean() < hi
        lo90, hi90 = bootstrap_ci(values, n_resamples=2000, level=0.90)
        assert lo < lo90 and hi90 < hi

    @pytest.mark.parametrize(
        "a, b, match",
        [([1.0, 2.0], [1.0], "same length"), ([1.0], [2.0], "at least 2"), ([1.0, np.nan], [1.0, 2.0], "nan")],
    )
    def test_invalid_input(self, a, b, match):
        with pytest.raises(ValueError, match=match):
            paired_bootstrap(a, b)


def test_holm_known_answer():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(holm([0.5, 0.9]), [1.0, 1.0])
    assert len(holm([])) == 0


def test_per_user_means_matches_the_evaluation_aggregation():
    from mars_rec.evaluation import _user_values

    users = np.array([3, 1, 3, 2, 1, 1])
    values = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 0.5])
    keys, means = per_user_means(values, users)
    assert keys.tolist() == [1, 2, 3]
    np.testing.assert_allclose(means, [0.5, 1.0, 0.5])
    np.testing.assert_allclose(means, _user_values(values, users))


# ---------------------------------------------------------------------------
# mars-rec compare
# ---------------------------------------------------------------------------


def _per_query(rng, n_users=40, queries_per_user=2, shift=0.0):
    users = np.repeat([f"u{i}" for i in range(n_users)], queries_per_user)
    base = np.random.default_rng(0).uniform(size=len(users))
    return pd.DataFrame(
        {
            "user": users,
            "query": np.arange(len(users)),
            "relevant": [f"i{q}" for q in range(len(users))],
            "ndcg@10": np.clip(base + shift + rng.normal(scale=0.01, size=len(users)), 0, None),
            "hit_rate@10": (base > 0.5).astype(float),
        }
    )


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_mod, "_get_results_dir", lambda: str(tmp_path))
    rng = np.random.default_rng(1)

    def make(task_id, frame):
        d = tmp_path / task_id / "eval" / "test"
        d.mkdir(parents=True)
        frame.to_parquet(d / "per_query.parquet", index=False)

    make("A", _per_query(rng))
    make("B", _per_query(rng, shift=0.1))
    make("A2", _per_query(rng))
    return make


def _compare(*args):
    return CliRunner().invoke(cli_mod.cli, ["compare", *args])


class TestCompareCommand:
    def test_detects_the_better_run(self, runs):
        result = _compare("--task-ids", "A,B", "--json", "--n-resamples", "500")
        assert result.exit_code == 0, result.output
        out = json.loads(result.output)
        (row,) = out["results"]
        assert out["by"] == "user" and out["n_queries"] == 80
        assert row["a"] == "A" and row["b"] == "B" and row["n"] == 40
        assert row["difference"] == pytest.approx(0.1, abs=0.01)
        assert row["ci_low"] > 0 and row["p_value"] < 0.01

    def test_table_holm_and_all_pairs(self, runs):
        result = _compare(
            "--task-ids", "A,B,A2", "--metric", "ndcg@10", "--metric", "hit_rate@10", "--holm", "--test", "permutation"
        )
        assert result.exit_code == 0, result.output
        assert "p (Holm)" in result.output and "95% CI" in result.output
        assert result.output.count("ndcg@10") == 3 and result.output.count("hit_rate@10") == 3  # 3 pairs each

    def test_by_query(self, runs):
        out = json.loads(_compare("--task-ids", "A,B", "--by", "query", "--json", "--n-resamples", "200").output)
        assert out["by"] == "query" and out["results"][0]["n"] == 80

    def test_deterministic(self, runs):
        args = ["--task-ids", "A,A2", "--json", "--n-resamples", "300", "--seed", "3"]
        assert _compare(*args).output == _compare(*args).output

    def test_refuses_different_queries_unless_intersect(self, runs):
        runs("C", _per_query(np.random.default_rng(4)).iloc[:60])
        result = _compare("--task-ids", "A,C")
        assert result.exit_code == 2 and "not evaluated on the same queries" in result.output
        out = json.loads(_compare("--task-ids", "A,C", "--intersect", "--json", "--n-resamples", "100").output)
        assert out["n_queries"] == 60

    def test_refuses_different_ground_truth(self, runs):
        frame = _per_query(np.random.default_rng(5))
        frame.loc[3, "relevant"] = "other"
        runs("D", frame)
        result = _compare("--task-ids", "A,D")
        assert result.exit_code == 2 and "different relevant items" in result.output

    def test_missing_per_query_file_explains_how_to_get_it(self, runs, tmp_path):
        (tmp_path / "OLD").mkdir()
        result = _compare("--task-ids", "A,OLD")
        assert result.exit_code == 2 and "mars-rec evaluate --task-id OLD --ranking-metrics" in result.output

    def test_unknown_metric_and_bad_ids(self, runs):
        assert "available" in _compare("--task-ids", "A,B", "--metric", "ndcg@7").output
        assert _compare("--task-ids", "A").exit_code == 2
        assert _compare("--task-ids", "A,A").exit_code == 2
        assert "not found" in _compare("--task-ids", "A,NOPE").output
