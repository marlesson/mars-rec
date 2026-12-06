"""``mars-rec compare`` pooled over seeds: ``;``-joined unit groups and ``--group-seeds`` (issue #94)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.stats import PAIRED_TESTS

# Per-query ndcg@10 of two models on two seeds; seed 7 evaluates user u3 instead of u2.
VALUES = {
    ("A", 42): {"u0": 0.1, "u1": 0.2, "u2": 0.3},
    ("B", 42): {"u0": 0.2, "u1": 0.2, "u2": 0.5},
    ("A", 7): {"u0": 0.0, "u1": 0.4, "u3": 0.1},
    ("B", 7): {"u0": 0.3, "u1": 0.4, "u3": 0.1},
}


def _frame(values: dict) -> pd.DataFrame:
    users = list(values)
    return pd.DataFrame(
        {
            "user": users,
            "query": [int(u[1:]) for u in users],
            "relevant": [f"i{u}" for u in users],
            "ndcg@10": list(values.values()),
        }
    )


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_mod, "_get_results_dir", lambda: str(tmp_path))

    def make(task_id, model, seed, values, complete=True, eval_dir=("eval", "test")):
        d = tmp_path / task_id
        (d / "/".join(eval_dir)).mkdir(parents=True)
        (d / "params.json").write_text(json.dumps({"project": "p", "recommender_module_class": model, "seed": seed}))
        if complete:
            (d / "_SUCCESS").write_text("")
        _frame(values).to_parquet(d / "/".join(eval_dir) / "per_query.parquet", index=False)

    for (model, seed), values in VALUES.items():
        make(f"{model}{seed}", model, seed, values)
    return make


def _compare(*args):
    result = CliRunner().invoke(cli_mod.cli, ["compare", *args])
    return result


def _json(result):
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout[result.stdout.index("{") :])


ARGS = ["--metric", "ndcg@10", "--json", "--n-resamples", "500", "--seed", "3"]


class TestPooled:
    def test_matches_a_hand_computed_reference(self, results):
        out = _json(_compare("--units", "A42;A7,B42;B7", *ARGS))
        (row,) = out["results"]
        # per user, averaged over the seeds that evaluate it: u0, u1, u2 (seed 42 only), u3 (seed 7 only)
        a = np.array([(0.1 + 0.0) / 2, (0.2 + 0.4) / 2, 0.3, 0.1])
        b = np.array([(0.2 + 0.3) / 2, (0.2 + 0.4) / 2, 0.5, 0.1])
        expected = PAIRED_TESTS["bootstrap"](a, b, n_resamples=500, level=0.95, seed=3).to_dict()
        for key, value in expected.items():
            assert row[key] == pytest.approx(value), key
        assert out["n_seeds"] == 2 and out["n_queries"] == [3, 3]
        assert row["per_seed_difference"] == pytest.approx([0.9 / 3 - 0.6 / 3, 0.8 / 3 - 0.5 / 3])

    def test_identical_sides(self, results):
        results("C42", "A", 42, VALUES[("A", 42)])
        results("C7", "A", 7, VALUES[("A", 7)])
        (row,) = _json(_compare("--units", "A42;A7,C42;C7", *ARGS))["results"]
        assert row["difference"] == 0 and row["p_value"] == 1

    def test_one_seed_is_the_plain_comparison(self, results):
        assert _json(_compare("--units", "A42,B42", *ARGS)) == _json(_compare("--task-ids", "A42,B42", *ARGS))

    def test_group_seeds_pairs_by_seed(self, results):
        explicit = _json(_compare("--units", "A7;A42,B7;B42", *ARGS))["results"][0]
        grouped = _compare("--task-ids", "A42,B7", "--group-seeds", *ARGS)
        assert "Pooling 2 seed(s)" in grouped.stderr
        row = _json(grouped)["results"][0]
        for key in ("difference", "ci_low", "ci_high", "p_value", "per_seed_difference"):
            assert row[key] == pytest.approx(explicit[key]), key

    def test_group_seeds_drops_unshared_seeds(self, results):
        results("A13", "A", 13, VALUES[("A", 42)])
        results("A99", "A", 99, VALUES[("A", 42)], complete=False)  # unfinished: ignored
        result = _compare("--task-ids", "A42,B42", "--group-seeds", *ARGS)
        assert "seed(s) [13] have no counterpart" in result.stderr
        assert _json(result)["n_seeds"] == 2

    def test_group_seeds_with_grid_units(self, results):
        for (model, seed), values in VALUES.items():
            if model == "A":
                results(f"A{seed}g", "Ag", seed, values, eval_dir=("eval", "g", "rerank", "test", "mmr"))
        # the grid suffix follows every seed of A42g's configuration
        out = _json(_compare("--units", "A42g:g/mmr,B42", "--group-seeds", *ARGS))
        assert out["n_seeds"] == 2

    def test_text_output_lists_per_seed_differences(self, results):
        result = _compare("--units", "A42;A7,B42;B7", "--metric", "ndcg@10", "--n-resamples", "100")
        assert result.exit_code == 0, result.output
        assert "2 seed pairs" in result.stdout and "per seed B - A" in result.stdout
        assert "+0.1000 +0.1000" in result.stdout


class TestErrors:
    def test_mismatched_group_lengths(self, results):
        result = _compare("--units", "A42;A7,B42", *ARGS)
        assert result.exit_code == 2 and "different lengths" in result.output

    def test_seed_order_mismatch_warns(self, results):
        result = _compare("--units", "A42;A7,B7;B42", "--intersect", *ARGS)
        assert "different seeds" in result.stderr

    def test_group_seeds_needs_single_units_and_no_grid(self, results):
        assert _compare("--units", "A42;A7,B42", "--group-seeds").exit_code == 2
        result = _compare("--task-ids", "A42", "--grid", "g", "--configs", "a,b", "--group-seeds")
        assert result.exit_code == 2 and "--group-seeds does not apply to --grid" in result.output

    def test_no_shared_seed(self, results):
        results("D5", "D", 5, VALUES[("A", 42)])
        result = _compare("--task-ids", "A42,D5", "--group-seeds", *ARGS)
        assert result.exit_code == 2 and "no seed is shared" in result.output
