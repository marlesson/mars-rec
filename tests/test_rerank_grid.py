"""Reranker grids evaluated with one scoring pass per split, and validation-based selection (issue #69)."""

from __future__ import annotations

import json
import os

import pandas as pd
import pytest

from mars_rec.reranking import (
    RerankConfig,
    expand_reranker_grid,
    load_reranker_grid,
    parse_objective,
    select_configurations,
)

GRID = {
    "rerankers": [
        {
            "reranker": "mars_rec.reranking.MMRReranker",
            "name": "mmr",
            "params": {"similarity_column": "genre", "lambda_": [0.3, 0.7]},
        },
        {
            "reranker": "mars_rec.reranking.ExposureControllerReranker",
            "name": "fair",
            "params": {"group_column": "genre", "strength": [1.0, 5.0]},
        },
    ]
}


# ---------------------------------------------------------------------------
# Grid expansion
# ---------------------------------------------------------------------------


class TestExpand:
    def test_product_names_and_identity_first(self):
        configs = expand_reranker_grid(GRID)
        # Only the varying parameters name a configuration.
        assert [c.name for c in configs] == [
            "identity",
            "mmr__lambda_=0.3",
            "mmr__lambda_=0.7",
            "fair__strength=1",
            "fair__strength=5",
        ]
        assert configs[0] == RerankConfig("identity", "identity", "mars_rec.reranking.IdentityReranker")
        assert [c.family for c in configs[1:]] == ["mmr", "mmr", "fair", "fair"]
        assert {c.params["lambda_"] for c in configs if c.family == "mmr"} == {0.3, 0.7}
        assert len({c.name for c in configs}) == len(configs)

    def test_single_entry_without_identity_and_literal_lists(self):
        configs = expand_reranker_grid(
            {
                "reranker": "mars_rec.reranking.ExposureControllerReranker",
                "params": {"group_column": "g", "target": [[0.5, 0.5]]},
            },
            include_identity=False,
        )
        assert len(configs) == 1
        assert configs[0].family == "ExposureControllerReranker"
        assert configs[0].params["target"] == [0.5, 0.5]

    def test_build_returns_fresh_instances(self):
        config = expand_reranker_grid(GRID)[-1]
        assert config.build() is not config.build()

    @pytest.mark.parametrize(
        "spec, match",
        [
            ({"rerankers": []}, "at least one entry"),
            ({"rerankers": [{"params": {}}]}, "missing 'reranker'"),
            ({"rerankers": [{"reranker": "x.Y", "weights": 1}]}, "unknown key"),
            ({"rerankers": [{"reranker": "x.Y", "params": {"a": []}}]}, "empty list"),
            ({"rerankers": [{"reranker": "x.Y"}, {"reranker": "x.Y"}]}, "duplicate configuration names"),
            ({"rerankers": ["x.Y"]}, "must be a mapping"),
        ],
    )
    def test_errors(self, spec, match):
        with pytest.raises(ValueError, match=match):
            expand_reranker_grid(spec)

    def test_load_from_a_run_file(self, tmp_path):
        path = tmp_path / "grid.toml"
        path.write_text(
            "[[rerankers]]\n"
            'reranker = "mars_rec.reranking.MMRReranker"\n'
            'name = "mmr"\n'
            'params = { similarity_column = "genre", lambda_ = [0.2, 0.8] }\n'
        )
        assert [c.name for c in load_reranker_grid(str(path))][1:] == [
            "mmr__lambda_=0.2",
            "mmr__lambda_=0.8",
        ]


# ---------------------------------------------------------------------------
# Selection on validation
# ---------------------------------------------------------------------------


def _summary():
    rows = []
    for split, shift in (("val", 0.0), ("test", 0.01)):
        for config, family, ndcg, tv in (
            ("identity", "identity", 0.30, 0.20),
            ("fair_1", "fair", 0.29, 0.08),
            ("fair_5", "fair", 0.25, 0.03),
            ("mmr_3", "mmr", 0.27, 0.15),
        ):
            rows.append(
                {"split": split, "config": config, "family": family, "ndcg@10": ndcg + shift, "exposure_tv@10": tv}
            )
    return pd.DataFrame(rows)


class TestSelect:
    def test_objective(self):
        assert parse_objective("ndcg@10") == ("ndcg@10", "max")
        assert parse_objective("gini@10:min") == ("gini@10", "min")
        with pytest.raises(ValueError, match="must be"):
            parse_objective("ndcg@10:up")

    def test_best_feasible_per_family_reported_on_test(self):
        selection = select_configurations(_summary(), "ndcg@10:max", "exposure_tv@10<=0.05").set_index("family")
        assert selection.loc["fair", "config"] == "fair_5" and bool(selection.loc["fair", "feasible"])
        assert selection.loc["fair", "val_ndcg@10"] == pytest.approx(0.25)
        assert selection.loc["fair", "test_ndcg@10"] == pytest.approx(0.26)
        assert selection.loc["fair", "test_exposure_tv@10"] == pytest.approx(0.03)
        # No feasible configuration: the closest one, flagged.
        assert selection.loc["identity", "config"] == "identity" and not selection.loc["identity", "feasible"]

    def test_unconstrained_takes_the_best(self):
        selection = select_configurations(_summary(), "ndcg@10").set_index("family")
        assert selection.loc["fair", "config"] == "fair_1"

    def test_errors(self):
        with pytest.raises(ValueError, match="not a column"):
            select_configurations(_summary(), "recall@10:max")
        with pytest.raises(ValueError, match="no 'val' rows"):
            select_configurations(_summary().query("split == 'test'"), "ndcg@10:max")


# ---------------------------------------------------------------------------
# run_rerank_grid on a trained run
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    import luigi

    from tests._fixtures.regression import build_training_task

    tmp = tmp_path_factory.mktemp("rerank_grid")
    mp = pytest.MonkeyPatch()
    mp.setenv("MARS_TEST_DATASET_DIR", str(tmp / "ds"))
    mp.chdir(tmp)
    luigi.task_register.Register.clear_instance_cache()
    task = build_training_task(
        project="tests._fixtures.rerank_project.rerank_project_config",
        ranking_metrics=True,
        ranking_item_group_column="genre",
    )
    task.requires().run()
    task.run()
    yield task
    mp.undo()


@pytest.fixture(scope="module")
def grid_run(trained):
    from mars_rec.simulation.training import SupervisedModelTraining, run_rerank_grid

    calls = []
    original = SupervisedModelTraining._score_ranking_queries
    mp = pytest.MonkeyPatch()

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    mp.setattr(SupervisedModelTraining, "_score_ranking_queries", counting)
    try:
        result = run_rerank_grid(
            trained.task_dir, GRID, select="ndcg@10:max", constraint="exposure_tv@10<=0.5", rerank_depth=8
        )
    finally:
        mp.undo()
    return result, len(calls)


class TestRunGrid:
    def test_scores_each_split_once(self, grid_run):
        result, n_calls = grid_run
        assert n_calls == 2  # val + test, whatever the number of configurations
        summary = result["summary"]
        assert len(summary) == 2 * 5
        assert list(summary["config"].iloc[:1]) == ["identity"]
        assert {"exposure_tv@10", "ndcg@10"} <= set(summary.columns)

    def test_artifacts(self, grid_run):
        result, _ = grid_run
        root = result["output_dir"]
        assert root.endswith(os.path.join("eval", "rerank-grid", "rerank"))
        assert pd.read_csv(os.path.join(root, "summary.csv")).shape[0] == 10
        assert set(pd.read_csv(os.path.join(root, "selection.csv"))["family"]) == {"identity", "mmr", "fair"}
        config = result["summary"]["config"].iloc[-1]
        for split in ("val", "test"):
            folder = os.path.join(root, split, config)
            assert os.path.exists(os.path.join(folder, "per_query.parquet"))
            with open(os.path.join(folder, "metrics.json")) as f:
                assert json.load(f)["rerank_config"] == {"name": config, "family": "fair", "split": split}

    def test_identity_matches_the_training_metrics(self, trained, grid_run):
        from mars_rec.utils.files import get_metadata_path

        summary = grid_run[0]["summary"]
        with open(get_metadata_path(trained.task_dir)) as f:
            before = json.load(f)["ranking_metrics"]
        row = summary[(summary["split"] == "test") & (summary["config"] == "identity")].iloc[0]
        for name, value in before.items():
            assert row[name] == pytest.approx(value), name

    @pytest.mark.parametrize("position", [1, 4])
    def test_same_as_a_single_configuration_evaluation(self, trained, grid_run, position):
        """Every grid row equals ``run_evaluate`` with that one reranker: stateful configurations are independent."""
        from mars_rec.simulation.training import run_evaluate

        config = expand_reranker_grid(GRID)[position]
        single = run_evaluate(
            trained.task_dir,
            reranker=config.reranker,
            reranker_params=config.params,
            rerank_depth=8,
            eval_name=f"single-{position}",
        )
        summary = grid_run[0]["summary"]
        row = summary[(summary["split"] == "test") & (summary["config"] == config.name)].iloc[0]
        for name, value in single["ranking_metrics"].items():
            assert row[name] == pytest.approx(value), name

    def test_errors(self, trained):
        from mars_rec.simulation.training import run_rerank_grid

        with pytest.raises(ValueError, match="needs the validation split"):
            run_rerank_grid(trained.task_dir, GRID, splits=("test",), select="ndcg@10")
        with pytest.raises(ValueError, match="splits must be"):
            run_rerank_grid(trained.task_dir, GRID, splits=("train",))
        with pytest.raises(ValueError, match="holds the model's own metrics"):
            run_rerank_grid(trained.task_dir, GRID, eval_name="test")
        with pytest.raises(TypeError, match="RerankConfig"):
            run_rerank_grid(trained.task_dir, ["x.Y"])
        with pytest.raises(FileNotFoundError):
            run_rerank_grid(os.path.join(trained.task_dir, "missing"), GRID)


class TestCli:
    def test_evaluate_grid_and_compare_configs(self, trained, tmp_path):
        from click.testing import CliRunner

        from mars_rec.cli import cli

        grid = tmp_path / "grid.json"
        grid.write_text(json.dumps(GRID))
        runner = CliRunner()
        res = runner.invoke(
            cli,
            [
                "evaluate",
                "--model-dir",
                trained.task_dir,
                "--reranker-grid",
                str(grid),
                "--name",
                "grid-cli",
                "--select",
                "ndcg@10:max",
                "--constraint",
                "exposure_tv@10<=0.5",
                "--rerank-depth",
                "8",
            ],
        )
        assert res.exit_code == 0, res.output
        assert "RERANKER GRID (5 configurations)" in res.output and "Selected on validation" in res.output

        configs = expand_reranker_grid(GRID)
        cmp = runner.invoke(
            cli,
            [
                "compare",
                "--task-ids",
                trained.task_dir,
                "--grid",
                "grid-cli",
                "--configs",
                f"identity,{configs[3].name}",
                "--n-resamples",
                "200",
                "--json",
            ],
        )
        assert cmp.exit_code == 0, cmp.output
        records = json.loads(cmp.output)["results"]
        assert records[0]["a"] == "identity" and records[0]["b"] == configs[3].name

    @pytest.mark.parametrize(
        "extra, message",
        [
            (["--reranker", "mars_rec.reranking.MMRReranker"], "exclusive"),
            (["--output", "x"], "use --name"),
            (["--constraint", "exposure_tv@10<=0.1"], "needs --select"),
        ],
    )
    def test_evaluate_grid_errors(self, trained, tmp_path, extra, message):
        from click.testing import CliRunner

        from mars_rec.cli import cli

        grid = tmp_path / "grid.json"
        grid.write_text(json.dumps(GRID))
        res = CliRunner().invoke(
            cli, ["evaluate", "--model-dir", trained.task_dir, "--reranker-grid", str(grid), *extra]
        )
        assert res.exit_code != 0 and message in res.output

    def test_select_without_grid(self, trained):
        from click.testing import CliRunner

        from mars_rec.cli import cli

        res = CliRunner().invoke(cli, ["evaluate", "--model-dir", trained.task_dir, "--select", "ndcg@10"])
        assert res.exit_code != 0 and "need --reranker-grid" in res.output

    def test_compare_grid_needs_one_run(self, trained):
        from click.testing import CliRunner

        from mars_rec.cli import cli

        res = CliRunner().invoke(
            cli, ["compare", "--task-ids", f"{trained.task_dir},x", "--grid", "g", "--configs", "a,b"]
        )
        assert res.exit_code != 0 and "one run" in res.output
