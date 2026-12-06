"""``mars-rec compare --target --against --match``: a baseline grid configuration at the target's level (#95)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.stats import PAIRED_TESTS
from mars_rec.tradeoff import MatchClause, matched_selection, parse_match

USERS = [f"u{i}" for i in range(6)]

# (config, family, val (hit_rate@1, exposure_tv@1), test (hit_rate@1, exposure_tv@1))
GRID = [
    ("identity", "identity", (0.32, 0.40), (0.31, 0.41)),
    ("fairco__lam=0.1", "fairco", (0.30, 0.25), (0.29, 0.26)),
    ("fairco__lam=1", "fairco", (0.28, 0.18), (0.27, 0.19)),
    ("fairco__lam=10", "fairco", (0.28, 0.10), (0.25, 0.12)),  # ties lam=1 on val: lam=1 is listed first
    ("mmr__l=0.5", "mmr", (0.29, 0.30), (0.28, 0.31)),
]
TARGET_GRID = [("identity", "identity", (0.29, 0.20), (0.28, 0.21))]

TARGET_HR = [1, 0, 1, 1, 0, 1]
LAM1_HR = [1, 0, 0, 1, 0, 0]


def _summary(rows):
    out = []
    for config, family, val, test in rows:
        for split, (hr, tv) in (("val", val), ("test", test)):
            out.append({"split": split, "config": config, "family": family, "hit_rate@1": hr, "exposure_tv@1": tv})
    return pd.DataFrame(out)


def _per_query(values):
    return pd.DataFrame(
        {
            "user": USERS,
            "query": range(len(USERS)),
            "relevant": [f"i{i}" for i in range(len(USERS))],
            "hit_rate@1": [float(v) for v in values],
        }
    )


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_mod, "_get_results_dir", lambda: str(tmp_path))

    def run(task_id, model, seed, grid=None, per_query=None, grid_per_query=None, val_eval=None):
        d = tmp_path / task_id
        d.mkdir()
        (d / "params.json").write_text(json.dumps({"project": "p", "recommender_module_class": model, "seed": seed}))
        (d / "_SUCCESS").write_text("")
        (d / "metadata.json").write_text(json.dumps({"ranking_metrics": {"exposure_tv@1": 0.21}}))
        if per_query is not None:
            (d / "eval" / "test").mkdir(parents=True)
            _per_query(per_query).to_parquet(d / "eval" / "test" / "per_query.parquet", index=False)
        if val_eval is not None:
            (d / "eval" / "val").mkdir(parents=True)
            (d / "eval" / "val" / "metrics.json").write_text(json.dumps({"ranking_metrics": val_eval}))
        if grid is not None:
            folder = d / "eval" / "g" / "rerank"
            folder.mkdir(parents=True)
            _summary(grid).to_csv(folder / "summary.csv", index=False)
            for config, values in (grid_per_query or {}).items():
                (folder / "test" / config).mkdir(parents=True)
                _per_query(values).to_parquet(folder / "test" / config / "per_query.parquet", index=False)

    run("T1", "Target", 1, grid=TARGET_GRID, per_query=TARGET_HR)
    run("B1", "Base", 1, grid=GRID, grid_per_query={"fairco__lam=1": LAM1_HR, "fairco__lam=10": LAM1_HR})
    return run


ARGS = ["--metric", "hit_rate@1", "--objective", "hit_rate@1:max", "--n-resamples", "300"]


def _compare(*args):
    return CliRunner().invoke(cli_mod.cli, ["compare", *args, *ARGS])


def _json(result):
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout[result.stdout.index("{") :])


class TestSelection:
    def test_best_val_objective_under_the_target_level_first_on_ties(self):
        clauses = parse_match("exposure_tv@1<=target")
        chosen = matched_selection(_summary(GRID), {"exposure_tv@1": 0.20}, clauses, ("hit_rate@1", "max"))
        assert chosen == [
            {"family": "fairco", "n_candidates": 3, "n_feasible": 2, "config": "fairco__lam=1"},
            {"family": "mmr", "n_candidates": 1, "n_feasible": 0, "config": None},
        ]

    def test_family_number_and_several_clauses(self):
        clauses = parse_match("exposure_tv@1<=target, hit_rate@1>=0.285")
        chosen = matched_selection(_summary(GRID), {"exposure_tv@1": 0.30}, clauses, ("hit_rate@1", "max"), "fairco")
        assert [c["config"] for c in chosen] == ["fairco__lam=0.1"]
        assert parse_match("x<0.5") == [MatchClause("x", "<", 0.5)]

    @pytest.mark.parametrize("text", ["", "x<=y", "x=target"])
    def test_parse_errors(self, text):
        with pytest.raises(ValueError):
            parse_match(text)

    def test_unknown_family_or_metric(self):
        clauses = parse_match("exposure_tv@1<=target")
        with pytest.raises(ValueError, match="no family"):
            matched_selection(_summary(GRID), {"exposure_tv@1": 0.2}, clauses, ("hit_rate@1", "max"), "nope")
        with pytest.raises(ValueError, match="ndcg@10"):
            matched_selection(_summary(GRID), {"exposure_tv@1": 0.2}, clauses, ("ndcg@10", "max"))


class TestCommand:
    def test_matched_comparison(self, results):
        out = _json(_compare("--target", "T1", "--against", "B1:g", "--match", "exposure_tv@1<=target", "--json"))
        assert out["target_source"] == ["identity of its grid 'g' (same queries as the baseline grid)"]
        by_family = {r["family"]: r for r in out["results"]}
        fairco, mmr = by_family["fairco"], by_family["mmr"]
        assert fairco["configs"] == ["fairco__lam=1"] and fairco["feasible"]
        matched = fairco["seeds"][0]["matched"]["exposure_tv@1"]
        assert matched == {"target_val": 0.20, "target_test": 0.21, "baseline_val": 0.18, "baseline_test": 0.19}
        (row,) = fairco["tests"]
        expected = PAIRED_TESTS["bootstrap"](
            np.array(LAM1_HR, float), np.array(TARGET_HR, float), n_resamples=300, level=0.95, seed=0
        )
        assert row["difference"] == pytest.approx(expected.difference)
        assert row["p_value"] == pytest.approx(expected.p_value)
        assert row["a"] == "baseline" and row["b"] == "target"
        assert not mmr["feasible"] and "tests" not in mmr  # reported, not skipped

    def test_text_output(self, results):
        res = _compare("--target", "T1", "--against", "B1:g", "--match", "exposure_tv@1<=target")
        assert res.exit_code == 0, res.output
        assert "fairco__lam=1" in res.stdout and "infeasible" in res.stdout
        assert "0.1800 / 0.2000" in res.stdout  # val exposure_tv@1, baseline / target
        assert "Warning" not in res.stderr

    def test_family_restriction(self, results):
        out = _json(
            _compare("--target", "T1", "--against", "B1:g/fairco", "--match", "exposure_tv@1<=target", "--json")
        )
        assert [r["family"] for r in out["results"]] == ["fairco"]

    def test_fallback_source_warns(self, results):
        results("T2", "Target2", 1, per_query=TARGET_HR, val_eval={"exposure_tv@1": 0.20})
        res = _compare("--target", "T2", "--against", "B1:g", "--match", "exposure_tv@1<=target", "--json")
        assert _json(res)["target_source"] == ["eval/val"]
        assert "another query sample" in res.stderr

    def test_grid_configuration_as_target(self, results):
        results("T3", "Target3", 1, grid=GRID, grid_per_query={"fairco__lam=10": TARGET_HR})
        out = _json(
            _compare(
                "--target",
                "T3:g/fairco__lam=10",
                "--against",
                "B1:g/fairco",
                "--match",
                "exposure_tv@1<=target",
                "--json",
            )
        )
        # target val tv 0.10: only lam=10 meets it on the baseline grid
        assert out["results"][0]["configs"] == ["fairco__lam=10"]

    def test_group_seeds_chooses_per_seed_and_pools(self, results):
        results("T2s", "Target", 2, grid=TARGET_GRID, per_query=TARGET_HR)
        results("B2s", "Base", 2, grid=GRID, grid_per_query={"fairco__lam=1": TARGET_HR})
        res = _compare(
            "--target", "T1", "--against", "B1:g/fairco", "--match", "exposure_tv@1<=target", "--group-seeds", "--json"
        )
        out = _json(res)
        assert out["n_seeds"] == 2
        (record,) = out["results"]
        assert record["configs"] == ["fairco__lam=1", "fairco__lam=1"]
        (row,) = record["tests"]
        assert row["n_seeds"] == 2 and row["per_seed_difference"][1] == 0

    @pytest.mark.parametrize(
        "args, message",
        [
            (["--target", "T1", "--against", "B1:g"], "needs --target, --against and --match"),
            (["--target", "T1", "--against", "B1", "--match", "x<=target"], "<run>:<grid>"),
            (["--target", "T1", "--against", "B1:nope", "--match", "exposure_tv@1<=target"], "does not exist"),
            (["--target", "T1", "--against", "B1:g", "--match", "x<=y"], "match clause"),
            (["--task-ids", "T1,B1", "--target", "T1", "--against", "B1:g", "--match", "x<=target"], "replace"),
        ],
    )
    def test_errors(self, results, args, message):
        res = _compare(*args)
        assert res.exit_code == 2 and message in res.output
