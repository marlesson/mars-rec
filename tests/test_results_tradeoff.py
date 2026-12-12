"""Trade-off reporting in ``mars-rec results``: Pareto front and budget selection on validation (issue #70)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.tradeoff import (
    Budget,
    aggregate_seeds,
    budget_selection,
    grid_rows,
    pareto_front,
    pareto_mask,
    parse_budget,
    parse_objective,
    parse_objectives,
    split_metrics,
)

# (task id, model, extra params, seed, (val ndcg, val tv), (test ndcg, test tv))
RUNS = [
    ("Base", "models.Base", {}, 1, (0.32, 0.25), (0.30, 0.26)),
    ("Mmr", "models.MMR", {"lambda": 0.7}, 1, (0.31, 0.20), (0.27, 0.08)),
    ("Fair05", "models.Fair", {"strength": 0.5}, 1, (0.30, 0.15), (0.28, 0.16)),
    ("Fair1", "models.Fair", {"strength": 1}, 1, (0.28, 0.09), (0.29, 0.12)),
    ("Fair2", "models.Fair", {"strength": 2}, 1, (0.25, 0.04), (0.26, 0.04)),
    ("Fair3", "models.Fair", {"strength": 3}, 1, (0.24, 0.05), (0.22, 0.05)),  # dominated on val by Fair2
]


def _write_run(parent: Path, task_id, model, extra, seed, val, test, with_val=True):
    run_dir = parent / task_id
    run_dir.mkdir()
    params = {
        "project": "proj.fair",
        "recommender_module_class": model,
        "recommender_extra_params": extra,
        "seed": seed,
        "monitor_metric": "val_ndcg@10",
        "monitor_mode": "max",
    }
    (run_dir / "params.json").write_text(json.dumps(params))
    best = {"loss": 0.5, "val_loss": 0.6}
    if with_val:
        best.update({"val_ndcg@10": val[0], "val_exposure_tv@10": val[1]})
    pd.DataFrame([{"epoch": 0, **best}]).to_csv(run_dir / "history.csv", index=False)
    meta = {
        "history": {"best_epoch": 0, "best_metrics": best},
        "ranking_metrics": {"ndcg@10": test[0], "exposure_tv@10": test[1]},
    }
    (run_dir / "metadata.json").write_text(json.dumps(meta))
    return run_dir


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    root = tmp_path / "results"
    root.mkdir()
    for spec in RUNS:
        _write_run(root, *spec)
    _write_run(root, "Old", "models.Base", {"x": 1}, 1, (0, 0), (0.5, 0.5), with_val=False)
    monkeypatch.setattr(cli_mod, "_get_results_dir", lambda: str(root))
    return root


def _results(*args):
    return CliRunner().invoke(cli_mod.cli, ["results", *args])


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestParsing:
    def test_objectives(self):
        assert parse_objective("ndcg@10") == ("ndcg@10", "max")
        assert parse_objectives("ndcg@10:max, exposure_tv@10:min") == [("ndcg@10", "max"), ("exposure_tv@10", "min")]
        for bad in ("ndcg@10:max", "ndcg@10:max,ndcg@10:min", "ndcg@10:best,x:min"):
            with pytest.raises(ValueError):
                parse_objectives(bad)

    def test_budget(self):
        assert parse_budget("exposure_tv@10<=0.2,0.1,0.05") == Budget("exposure_tv@10", "<=", (0.2, 0.1, 0.05))
        assert parse_budget("coverage@10 >= 0.3").bounds == (0.3,)
        for bad in ("exposure_tv@10", "exposure_tv@10<=", "exposure_tv@10<=a,b", "<=0.1"):
            with pytest.raises(ValueError, match="budget"):
                parse_budget(bad)

    def test_split_metrics(self):
        got = split_metrics({"ndcg@10": 0.3, "val_ndcg@10": 0.2}, {"recall@10": 0.4}, ["ndcg@10", "recall@10"])
        assert got["test:ndcg@10"] == 0.3 and got["val:ndcg@10"] == 0.2
        assert got["val:recall@10"] == 0.4  # from eval/val
        assert math.isnan(got["test:recall@10"])


class TestPareto:
    def test_mask(self):
        values = np.array([[1, 1], [2, 2], [0, 3], [1, 1], [3, 0]], dtype=float)
        assert pareto_mask(values).tolist() == [True, False, True, True, True]  # ties do not dominate

    def test_front_on_val_sorted_by_first_objective(self):
        frame = pd.DataFrame(
            [
                {"task_id": t, "group": m, "val:ndcg@10": v[0], "val:tv": v[1], "test:ndcg@10": te[0], "test:tv": te[1]}
                for t, m, _, _, v, te in RUNS
            ]
        )
        front = pareto_front(frame, [("ndcg@10", "max"), ("tv", "min")])
        assert front["task_id"].tolist() == ["Base", "Mmr", "Fair05", "Fair1", "Fair2"]
        on_test = pareto_front(frame, [("ndcg@10", "max"), ("tv", "min")], select_on="test")
        assert "Fair3" not in on_test["task_id"].tolist() and "Fair05" not in on_test["task_id"].tolist()


class TestBudget:
    def frame(self):
        return pd.DataFrame(
            [
                {
                    "task_id": t,
                    "group": m.split(".")[-1],
                    "val:ndcg@10": v[0],
                    "val:exposure_tv@10": v[1],
                    "test:ndcg@10": te[0],
                    "test:exposure_tv@10": te[1],
                }
                for t, m, _, _, v, te in RUNS
            ]
        )

    def test_selection_on_val_differs_from_test(self):
        budget = parse_budget("exposure_tv@10<=0.2,0.1")
        on_val = budget_selection(self.frame(), ("ndcg@10", "max"), budget).set_index(["group", "budget"])
        assert on_val.loc[("Fair", "<=0.1"), "task_id"] == "Fair1"
        assert on_val.loc[("Fair", "<=0.1"), "test:exposure_tv@10"] == pytest.approx(0.12)  # violated on test: shown
        assert on_val.loc[("Fair", "<=0.2"), "task_id"] == "Fair05"
        assert on_val.loc[("MMR", "<=0.2"), "task_id"] == "Mmr"
        assert not on_val.loc[("MMR", "<=0.1"), "feasible"] and pd.isna(on_val.loc[("MMR", "<=0.1"), "task_id"])
        assert not on_val.loc[("Base", "<=0.2"), "feasible"]

        on_test = budget_selection(self.frame(), ("ndcg@10", "max"), budget, select_on="test")
        on_test = on_test.set_index(["group", "budget"])
        assert on_test.loc[("Fair", "<=0.1"), "task_id"] == "Fair2"
        assert on_test.loc[("MMR", "<=0.1"), "task_id"] == "Mmr"

    def test_missing_metric(self):
        with pytest.raises(ValueError, match="no run has val:coverage@10"):
            budget_selection(self.frame(), ("ndcg@10", "max"), parse_budget("coverage@10>=0.1"))

    def test_aggregate_seeds(self):
        frame = pd.DataFrame(
            {"task_id": ["a", "b", "c"], "_config": ["x", "x", "y"], "val:m": [0.1, 0.3, 0.5], "test:m": [1, 1, 2]}
        )
        agg = aggregate_seeds(frame).set_index("_config")
        assert agg.loc["x", "val:m"] == pytest.approx(0.2) and agg.loc["x", "n_seeds"] == 2
        assert agg.loc["x", "val:m_std"] == pytest.approx(np.std([0.1, 0.3], ddof=1))
        assert agg.loc["x", "task_id"] == "a (+1)" and math.isnan(agg.loc["y", "val:m_std"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCli:
    def test_budget_table(self, results_dir):
        res = _results("--budget", "exposure_tv@10<=0.2,0.1", "--objective", "ndcg@10:max")
        assert res.exit_code == 0, res.output
        assert "1 run(s) without validation ranking metrics left out" in res.output
        assert "chosen on val" in res.output
        lines = {
            line.split()[0]: line
            for line in res.output.split("Chosen runs:")[0].splitlines()
            if line.split()[:1] in (["Fair"], ["MMR"], ["Base"])
        }
        assert "0.2900 (exposure_tv@10 0.1200)" in lines["Fair"]  # chosen on val: Fair1
        assert "0.2800 (exposure_tv@10 0.1600)" in lines["Fair"]
        assert lines["Base"].count("—") == 2
        assert "Chosen runs:" in res.output and "Fair1" in res.output

    def test_budget_on_test_is_labelled(self, results_dir):
        res = _results("--budget", "exposure_tv@10<=0.1", "--select-on", "test")
        assert res.exit_code == 0, res.output
        assert "WARNING: selecting on the test split" in res.output
        assert "0.2600 (exposure_tv@10 0.0400)" in res.output  # Fair2

    def test_group_by_param_and_regex(self, results_dir):
        res = _results("--budget", "exposure_tv@10<=0.2", "--group-by", "strength")
        assert res.exit_code == 0, res.output
        assert "0.5 " in res.output and "\n2 " in res.output
        res = _results("--budget", "exposure_tv@10<=0.2", "--group-by", r"re:^(\w+)")
        assert res.exit_code == 0, res.output
        assert "Fair " in res.output and "MMR " in res.output
        assert _results("--budget", "exposure_tv@10<=0.2", "--group-by", "re:(").exit_code != 0

    def test_pareto_and_plot(self, results_dir, tmp_path):
        plot = tmp_path / "pareto.svg"
        res = _results("--pareto", "ndcg@10:max,exposure_tv@10:min", "--plot", str(plot))
        assert res.exit_code == 0, res.output
        assert "5 of 6 run(s)" in res.output
        assert "Fair3" not in res.output and "Fair2" in res.output
        assert "ndcg@10 (val)" in res.output and "ndcg@10 (test)" in res.output
        assert plot.exists() and plot.read_text().lstrip().startswith("<?xml")

    def test_group_seeds(self, results_dir):
        _write_run(results_dir, "Fair2b", "models.Fair", {"strength": 2}, 2, (0.27, 0.04), (0.28, 0.06))
        res = _results("--budget", "exposure_tv@10<=0.05", "--group-seeds")
        assert res.exit_code == 0, res.output
        assert "0.2700 ± 0.0141 (exposure_tv@10 0.0500 ± 0.0141)" in res.output  # mean of the two seeds

    @pytest.mark.parametrize(
        "args, message",
        [
            (["--pareto", "ndcg@10:max,exposure_tv@10:min", "--budget", "exposure_tv@10<=0.1"], "separate reports"),
            (["--budget", "exposure_tv@10<=0.1", "--plot", "x.svg"], "needs --pareto"),
            (["--pareto", "ndcg@10:max"], "two or more"),
            (["--budget", "nope"], "budget"),
            (["--plot", "x.svg"], "need --pareto or --budget"),
            (["--budget", "coverage@10>=0.1"], "no run has"),
        ],
    )
    def test_errors(self, results_dir, args, message):
        res = _results(*args)
        assert res.exit_code != 0 and message in res.output

    def test_plain_results_unchanged(self, results_dir):
        res = _results("--metric", "ndcg@10")
        assert res.exit_code == 0 and "Total: 7 run(s)" in res.output


def test_sweep_filter_applies_to_the_tradeoff_report(results_dir, tmp_path, monkeypatch):
    """``results --sweep X --budget …`` chooses among the sweep's runs only."""
    from mars_rec.utils import files

    sweep_dir = tmp_path / "out" / "sweeps" / "s1"
    sweep_dir.mkdir(parents=True)
    (sweep_dir / "sweep.json").write_text(json.dumps({"runs": [{"task_id": "Fair2"}, {"task_id": "Fair3"}]}))
    monkeypatch.setattr(files, "OUTPUT_PATH", str(tmp_path / "out"))
    res = _results("--sweep", "s1", "--budget", "exposure_tv@10<=0.1")
    assert res.exit_code == 0, res.output
    chosen = res.output.split("Chosen runs:")[1]
    assert "Fair2" in chosen and "Fair1" not in chosen and "MMR" not in res.output


# ---------------------------------------------------------------------------
# Reranker-grid configurations as candidates (issue #80)
# ---------------------------------------------------------------------------


def _write_grid(run_dir: Path, name: str, configs):
    """``eval/<name>/rerank/summary.csv``: configs = [(config, family, (val ndcg, val tv), (test ndcg, test tv))]."""
    rows = []
    for config, family, val, test in configs:
        for split, (ndcg, tv) in (("val", val), ("test", test)):
            rows.append({"split": split, "config": config, "family": family, "ndcg@10": ndcg, "exposure_tv@10": tv})
    folder = run_dir / "eval" / name / "rerank"
    folder.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(folder / "summary.csv", index=False)


GRID = [
    ("identity", "identity", (0.32, 0.25), (0.30, 0.26)),
    ("fair__strength=1", "fair", (0.31, 0.12), (0.29, 0.11)),
    ("fair__strength=3", "fair", (0.30, 0.06), (0.28, 0.07)),
    ("fair__strength=10", "fair", (0.27, 0.02), (0.27, 0.03)),
]


class TestGridCandidates:
    def test_grid_rows(self):
        from mars_rec.tradeoff import grid_rows

        frame = pd.DataFrame(
            [
                {"split": s, "config": c, "family": f, "ndcg@10": v[0] if s == "val" else t[0]}
                for c, f, v, t in GRID
                for s in ("val", "test")
            ]
        )
        rows = grid_rows(frame, ["ndcg@10", "exposure_tv@10"], "Base", "Base", "cfg", "g")
        assert [r["task_id"] for r in rows] == [
            "Base/g/fair__strength=1",
            "Base/g/fair__strength=3",
            "Base/g/fair__strength=10",
        ]
        assert rows[0]["group"] == "Base/fair" and rows[0]["_config"] == "cfg|g|fair__strength=1"
        assert rows[0]["val:ndcg@10"] == 0.31 and rows[0]["test:ndcg@10"] == 0.29
        assert math.isnan(rows[0]["val:exposure_tv@10"])  # metric absent from the grid
        assert len(grid_rows(frame, ["ndcg@10"], "Base", "Base", "cfg", "g", include_identity=True)) == 4

    def test_budget_selects_per_family_on_val_next_to_trained_runs(self, results_dir):
        _write_grid(results_dir / "Base", "rerank-grid", GRID)
        res = _results("--budget", "exposure_tv@10<=0.1,0.05", "--include-rerank-grids")
        assert res.exit_code == 0, res.output
        assert "3 reranker-grid configuration(s) included" in res.output
        table = res.output.split("Chosen runs:")[0]
        line = next(line for line in table.splitlines() if line.startswith("Base/fair"))
        # <=0.1: best val ndcg among val tv <= 0.1 is strength=3 (0.30) -> test 0.28 (tv 0.07)
        # <=0.05: only strength=10 -> test 0.27 (tv 0.03)
        assert "0.2800 (exposure_tv@10 0.0700)" in line and "0.2700 (exposure_tv@10 0.0300)" in line
        chosen = res.output.split("Chosen runs:")[1]
        assert "Base/rerank-grid/fair__strength=3" in chosen and "Fair1" in chosen
        assert "identity" not in res.output  # the identity configuration is the run itself

    def test_named_grid_and_missing_grid(self, results_dir):
        _write_grid(results_dir / "Base", "g1", GRID)
        _write_grid(results_dir / "Mmr", "g2", [("mmr__lambda_=0.5", "mmr", (0.30, 0.04), (0.29, 0.05))])
        res = _results("--budget", "exposure_tv@10<=0.05", "--include-rerank-grids", "g2")
        assert res.exit_code == 0, res.output
        assert "1 reranker-grid configuration(s)" in res.output and "MMR/mmr" in res.output
        missing = _results("--budget", "exposure_tv@10<=0.05", "--include-rerank-grids", "nope")
        assert missing.exit_code != 0 and "no reranker grid 'nope'" in missing.output
        alone = _results("--include-rerank-grids")
        assert alone.exit_code != 0 and "need --pareto or --budget" in alone.output

    def test_pareto_with_grid_rows(self, results_dir):
        _write_grid(results_dir / "Base", "rerank-grid", GRID)
        res = _results("--pareto", "ndcg@10:max,exposure_tv@10:min", "--include-rerank-grids")
        assert res.exit_code == 0, res.output
        assert "Base/fair" in res.output and "9 run(s)" in res.output  # 6 trained + 3 grid configurations

    def test_group_seeds_merges_grid_configurations(self, results_dir):
        _write_run(results_dir, "Base2", "models.Base", {}, 2, (0.33, 0.24), (0.31, 0.25))
        _write_grid(results_dir / "Base", "rerank-grid", GRID)
        _write_grid(
            results_dir / "Base2",
            "rerank-grid",
            [("fair__strength=10", "fair", (0.29, 0.02), (0.29, 0.05))],
        )
        res = _results("--budget", "exposure_tv@10<=0.05", "--include-rerank-grids", "--group-seeds")
        assert res.exit_code == 0, res.output
        # strength=10 over the two seeds: val ndcg (0.27 + 0.29) / 2 = 0.28, test (0.27 + 0.29) / 2
        assert "0.2800 ± 0.0141 (exposure_tv@10 0.0400 ± 0.0141)" in res.output


def test_compare_a_run_with_a_grid_configuration_of_another_run(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    users = np.repeat([f"u{i}" for i in range(30)], 2)
    base = rng.uniform(size=len(users))

    def frame(shift):
        return pd.DataFrame(
            {
                "user": users,
                "query": np.arange(len(users)),
                "relevant": [f"i{q}" for q in range(len(users))],
                "ndcg@10": base + shift,
            }
        )

    run_eval = tmp_path / "RunA" / "eval" / "test"
    run_eval.mkdir(parents=True)
    frame(0.0).to_parquet(run_eval / "per_query.parquet", index=False)
    grid = tmp_path / "RunB" / "eval" / "g" / "rerank" / "test" / "fair__strength=3"
    grid.mkdir(parents=True)
    frame(-0.05).to_parquet(grid / "per_query.parquet", index=False)
    monkeypatch.setattr(cli_mod, "_get_results_dir", lambda: str(tmp_path))

    res = CliRunner().invoke(
        cli_mod.cli, ["compare", "--units", "RunA,RunB:g/fair__strength=3", "--n-resamples", "200", "--json"]
    )
    assert res.exit_code == 0, res.output
    (record,) = json.loads(res.output)["results"]
    assert record["a"] == "RunA" and record["b"] == "RunB:g/fair__strength=3"
    assert record["difference"] == pytest.approx(-0.05)

    for args, message in (
        (["--units", "RunA"], "two or more"),
        (["--units", "RunA,RunB:g/"], "expected"),
        (["--units", "RunA,RunB:g/x", "--grid", "g"], "drop --grid"),
        ([], "either --task-ids or --units"),
        (["--units", "RunA,RunB:g/missing"], "does not exist"),
    ):
        bad = CliRunner().invoke(cli_mod.cli, ["compare", *args])
        assert bad.exit_code != 0 and message in bad.output, (args, bad.output)


# ---------------------------------------------------------------------------
# Method leaderboard: grid configurations grouped by family across base runs (issue #96)
# ---------------------------------------------------------------------------

MMR_GRID = [
    ("identity", "identity", (0.31, 0.20), (0.27, 0.08)),
    ("fair__strength=3", "fair", (0.305, 0.05), (0.25, 0.06)),
]


class TestGridFamilyGroups:
    @pytest.fixture
    def grids(self, results_dir):
        _write_grid(results_dir / "Base", "g", GRID)
        _write_grid(results_dir / "Mmr", "g", MMR_GRID)
        return results_dir

    def _chosen(self, res):
        assert res.exit_code == 0, res.output
        return res.output.split("Chosen runs:")[1]

    def test_one_group_per_family_across_bases(self, grids):
        res = _results("--budget", "exposure_tv@10<=0.1", "--include-rerank-grids", "--grid-group", "family")
        table = res.output.split("Chosen runs:")[0]
        line = next(line for line in table.splitlines() if line.startswith("fair "))
        # val tv <= 0.1: Base strength=3 (val 0.30) vs Mmr strength=3 (val 0.305) -> Mmr's, test 0.25 (tv 0.06)
        assert "0.2500 (exposure_tv@10 0.0600)" in line
        assert not any(line.startswith(("Base/fair", "MMR/fair")) for line in table.splitlines())
        assert "more optimistic" in res.output
        chosen = self._chosen(res)
        row = next(line for line in chosen.splitlines() if " fair " in line)
        assert "Mmr/g/fair__strength=3" in row and "g/fair__strength=3" in row
        # run rows (the model's own score) keep their run groups, identity rows stay out
        assert any(line.split()[2:3] == ["Fair"] for line in chosen.splitlines())
        assert "identity" not in res.output

    def test_rank_by_test_objective(self, grids):
        chosen = self._chosen(
            _results("--budget", "exposure_tv@10<=0.1", "--include-rerank-grids", "--grid-group", "family")
        )
        rows = [line.split() for line in chosen.splitlines()[2:] if line.strip()]
        # feasible groups (MMR's val tv is 0.20): Fair (Fair1, test 0.29), fair (Mmr grid, test 0.25)
        assert [(r[1], r[2]) for r in rows] == [("1", "Fair"), ("2", "fair")]

    def test_family_map_merges_groups(self, grids):
        res = _results(
            "--budget",
            "exposure_tv@10<=0.1",
            "--include-rerank-grids",
            "--grid-group",
            "family",
            "--family-map",
            "fair|Fair=Fairness,nope.*=X",
        )
        chosen = self._chosen(res)
        assert "pattern 'nope.*' matches no group" in res.stderr
        (row,) = [line for line in chosen.splitlines() if "Fairness" in line]
        assert "Mmr/g/fair__strength=3" in row  # best val among the Fair runs and the fair grid rows

    def test_default_grouping_unchanged(self, grids):
        res = _results("--budget", "exposure_tv@10<=0.1", "--include-rerank-grids")
        table = res.output.split("Chosen runs:")[0]
        assert any(line.startswith("Base/fair") for line in table.splitlines())
        assert any(line.startswith("MMR/fair") for line in table.splitlines())

    def test_errors(self, grids):
        res = _results("--budget", "exposure_tv@10<=0.1", "--grid-group", "family")
        assert res.exit_code != 0 and "needs --include-rerank-grids" in res.output
        res = _results("--budget", "exposure_tv@10<=0.1", "--family-map", "nolabel")
        assert res.exit_code != 0 and "'<regex>=<label>'" in res.output
        assert _results("--grid-group", "family").exit_code != 0


def test_parse_family_map_and_map_groups():
    from mars_rec.tradeoff import map_groups, parse_family_map

    mapping = parse_family_map("fair__lam=.*=Lam, fair.*=Fair ,x=Y")
    assert [(p.pattern, label) for p, label in mapping] == [("fair__lam=.*", "Lam"), ("fair.*", "Fair"), ("x", "Y")]
    renamed, unmatched = map_groups(pd.Series(["fair__lam=1", "fairco", "other"]), mapping)
    assert renamed.tolist() == ["Lam", "Fair", "other"] and unmatched == ["x"]
    with pytest.raises(ValueError, match="unterminated"):
        parse_family_map("(=x")


# ---------------------------------------------------------------------------
# A run ranked through its grid's identity row (issue #102)
# ---------------------------------------------------------------------------

# "Old" was trained without val ranking metrics; its grid evaluated them
OLD_GRID = [
    ("identity", "identity", (0.40, 0.10), (0.35, 0.12)),
    ("fair__strength=1", "fair", (0.20, 0.05), (0.20, 0.05)),
]
IDENTITY_ARGS = ("--budget", "exposure_tv@10<=0.3", "--include-rerank-grids", "--include-identity")


class TestIdentityCandidates:
    @pytest.fixture
    def grids(self, results_dir):
        _write_grid(results_dir / "Base", "g", GRID)
        _write_grid(results_dir / "Old", "g", OLD_GRID)
        return results_dir

    def _chosen_rows(self, res):
        assert res.exit_code == 0, res.output
        chosen = res.output.split("Chosen runs:")[1]
        return [line.split() for line in chosen.splitlines()[2:] if line.strip()]

    def test_grid_rows_identity_in_run_group(self):
        summary = pd.DataFrame(
            [
                {"split": split, "config": c, "family": f, "ndcg@10": (v if split == "val" else t)[0]}
                for c, f, v, t in GRID
                for split in ("val", "test")
            ]
        )
        for by_family in (False, True):
            got = grid_rows(
                summary, ["ndcg@10"], "R", "Base", "k", "g", include_identity=True, group_by_family=by_family
            )
            identity = next(r for r in got if r["config"] == "g/identity")
            assert identity["group"] == "Base" and identity["source"] == "identity"
            assert identity["_config"] == "k|g|identity" and identity["val:ndcg@10"] == 0.32

    def test_run_without_val_metrics_ranked_by_identity(self, grids):
        res = _results(*IDENTITY_ARGS)
        rows = self._chosen_rows(res)
        top = rows[0]
        # Old's identity (val 0.40) beats Base's (0.32) in group Base; test values from the grid
        assert top[2:5] == ["Base", "0.3500", "Old/g/identity"] and top[-1] == "g/identity"
        assert "2 run(s) represented by their grid's identity row" in res.output
        assert not any(r[3] == "Base" and r[-1] == "score)" for r in rows)  # Base's run row replaced
        assert "without validation ranking metrics" not in res.output  # Old no longer dropped

    def test_family_grouping_keeps_run_group(self, grids):
        rows = self._chosen_rows(_results(*IDENTITY_ARGS, "--grid-group", "family"))
        groups = {r[2] for r in rows}
        assert "Base" in groups and "identity" not in groups and "fair" in groups

    def test_default_leaves_identity_out(self, grids):
        res = _results(*IDENTITY_ARGS[:-1])
        assert res.exit_code == 0 and "identity" not in res.output

    def test_seeds_merged(self, grids):
        _write_run(grids, "Base2", "models.Base", {}, 2, (0.30, 0.20), (0.29, 0.21))
        _write_grid(grids / "Base2", "g", [("identity", "identity", (0.30, 0.20), (0.28, 0.22))])
        # tv >= 0.2 on val leaves Old's identity (0.10) out of group Base
        res = _results("--budget", "exposure_tv@10>=0.2", *IDENTITY_ARGS[2:], "--group-seeds")
        assert res.exit_code == 0, res.output
        chosen = res.output.split("Chosen runs:")[1]
        # Base (seed 1) and Base2 (seed 2) identity rows -> one mean ± std row, test (0.30 + 0.28) / 2
        assert "0.2900 ± 0.0141" in chosen
        assert "with and without a grid identity row" not in res.stderr

    def test_mixed_seeds_warn(self, grids):
        _write_run(grids, "Base2", "models.Base", {}, 2, (0.30, 0.20), (0.29, 0.21))
        res = _results(*IDENTITY_ARGS, "--group-seeds")
        assert res.exit_code == 0, res.output
        assert "1 configuration(s) have seeds with and without a grid identity row" in res.stderr

    def test_errors(self, grids):
        res = _results("--budget", "exposure_tv@10<=0.3", "--include-identity")
        assert res.exit_code != 0 and "needs --include-rerank-grids" in res.output
        res = _results("--include-identity")
        assert res.exit_code != 0 and "need --pareto or --budget" in res.output
