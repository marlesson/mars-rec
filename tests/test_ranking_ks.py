"""Configurable ranking cut-offs (``ranking_ks``) and exposure cut-off (``ranking_exposure_k``), issue #92."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.reranking import ExposureControllerReranker, RerankContext, RerankQuery, Reranker

MODULE = __name__
PROJECT = "tests._fixtures.rerank_project.rerank_project_config"


class ContextRecorder(Reranker):
    """Keeps the model order; records the context's exposure cut-off."""

    seen: list = []

    def reset(self, context: RerankContext) -> None:
        super().reset(context)
        ContextRecorder.seen.append(context.exposure_k)

    def rerank(self, query: RerankQuery, n: int) -> np.ndarray:
        return np.arange(min(n, len(query.candidates)))


def _train(tmp_path_factory, name, **overrides):
    import luigi

    from tests._fixtures.regression import build_training_task

    tmp = tmp_path_factory.mktemp(name)
    mp = pytest.MonkeyPatch()
    mp.setenv("MARS_TEST_DATASET_DIR", str(tmp / "ds"))
    mp.chdir(tmp)
    luigi.task_register.Register.clear_instance_cache()
    task = build_training_task(project=PROJECT, ranking_metrics=True, ranking_item_group_column="genre", **overrides)
    task.requires().run()
    task.run()
    return task, mp


@pytest.fixture(scope="module")
def custom_run(tmp_path_factory):
    task, mp = _train(
        tmp_path_factory,
        "ks_custom",
        ranking_ks=[1, 5, 10],
        ranking_exposure_k=1,
        monitor_metric="val_hit_rate@1",
        monitor_mode="max",
    )
    yield task
    mp.undo()


@pytest.fixture(scope="module")
def default_run(tmp_path_factory):
    task, mp = _train(tmp_path_factory, "ks_default")
    yield task
    mp.undo()


class TestParameters:
    def _task(self, **overrides):
        from tests._fixtures.regression import build_training_task

        return build_training_task(project=PROJECT, **overrides)

    def test_default_task_id_unchanged(self):
        default = self._task()
        params = default.to_str_params(only_significant=True)
        assert "ranking_ks" not in params and "ranking_exposure_k" not in params
        assert self._task(ranking_ks=[5, 10, 20]).task_id == default.task_id  # explicit default
        assert self._task(ranking_ks=[1, 5, 10]).task_id != default.task_id
        assert self._task(ranking_exposure_k=20).task_id != default.task_id

    def test_exposure_k_rule(self):
        assert self._task().exposure_k == 10
        assert self._task(ranking_ks=[1, 3]).exposure_k == 3  # no k >= 10: the largest
        assert self._task(ranking_ks=[1, 20, 50]).exposure_k == 20
        assert self._task(ranking_ks=[1, 10], ranking_exposure_k=1).exposure_k == 1

    @pytest.mark.parametrize(
        "overrides, match",
        [
            ({"ranking_ks": [1, 10], "ranking_exposure_k": 5}, "must be one of ranking_ks"),
            ({"ranking_ks": [0, 10]}, "positive integers"),
            (
                {"monitor_metric": "val_hit_rate@1", "monitor_mode": "max"},
                r"k=1, which is not in ranking_ks=\[5, 10, 20\]",
            ),
            ({"monitor_constraint": "val_ndcg@3>=0.1"}, "add 3 to ranking_ks"),
        ],
    )
    def test_fails_fast(self, overrides, match):
        with pytest.raises(ValueError, match=match):
            self._task(**overrides)

    def test_monitor_metric_at_a_configured_k(self):
        task = self._task(ranking_ks=[1, 10], monitor_metric="val_hit_rate@1", monitor_mode="max")
        assert task.monitored_ranking_metric == "hit_rate@1"


class TestTrainedRun:
    def test_metrics_at_every_configured_k(self, custom_run):
        from mars_rec.utils.files import get_eval_dir, get_metadata_path

        with open(get_metadata_path(custom_run.task_dir)) as f:
            meta = json.load(f)
        metrics = meta["ranking_metrics"]
        for name in ("hit_rate@1", "ndcg@1", "exposure_tv@1", "group_share_a@1", "ndcg@5", "ndcg@10"):
            assert name in metrics, name
        assert not any(k.endswith("@20") for k in metrics)
        assert meta["ranking_protocol"]["ks"] == [1, 5, 10] and meta["ranking_protocol"]["exposure_k"] == 1
        test_dir = get_eval_dir(custom_run.task_dir, "test")
        with open(os.path.join(test_dir, "metrics.json")) as f:
            assert "hit_rate@1" in json.load(f)["ranking_metrics"]
        per_query = pd.read_parquet(os.path.join(test_dir, "per_query.parquet"))
        assert {"hit_rate@1", "ndcg@1"} <= set(per_query.columns)

    def test_validation_monitors_hit_rate_at_1(self, custom_run):
        from mars_rec.utils.files import get_history_path

        history = pd.read_csv(get_history_path(custom_run.task_dir))
        assert "val_hit_rate@1" in history.columns and history["val_hit_rate@1"].notna().all()

    def test_rerankers_get_the_exposure_cutoff(self, custom_run):
        ContextRecorder.seen = []
        context = custom_run._rerank_context(ContextRecorder())
        assert context.exposure_k == 1
        controller = ExposureControllerReranker(group_column="genre", exposure_k="eval")
        controller.reset(custom_run._rerank_context(controller))
        assert controller._k == 1  # drives exposure_tv@1

        from mars_rec.simulation.training import run_evaluate

        run_evaluate(custom_run.task_dir, reranker=f"{MODULE}.ContextRecorder", rerank_depth=8, eval_name="rec")
        assert ContextRecorder.seen == [1]


class TestEvaluateOverride:
    def test_grid_at_other_cutoffs_and_tradeoff_selection(self, default_run, tmp_path, monkeypatch):
        grid = tmp_path / "grid.toml"
        grid.write_text(
            '[[rerankers]]\nreranker = "mars_rec.reranking.ExposureControllerReranker"\nname = "fair"\n'
            'params = { group_column = "genre", exposure_k = "eval", strength = [1.0, 50.0] }\n'
        )
        ContextRecorder.seen = []
        args = ["evaluate", "--model-dir", default_run.task_dir, "--reranker-grid", str(grid)]
        res = CliRunner().invoke(cli_mod.cli, [*args, "--ks", "1,5", "--exposure-k", "1", "--rerank-depth", "8"])
        assert res.exit_code == 0, res.output
        summary = pd.read_csv(os.path.join(default_run.task_dir, "eval", "rerank-grid", "rerank", "summary.csv"))
        assert {"hit_rate@1", "exposure_tv@1", "ndcg@5"} <= set(summary.columns)
        assert "ndcg@10" not in summary.columns
        assert "exposure_tv@1" in res.output  # the printed table uses the exposure cut-off

        monkeypatch.setattr(cli_mod, "_get_results_dir", lambda: os.path.dirname(default_run.task_dir))
        res = CliRunner().invoke(
            cli_mod.cli,
            [
                "results",
                "--budget",
                "exposure_tv@1<=1.0",
                "--objective",
                "hit_rate@1:max",
                "--include-rerank-grids",
                "--select-on",
                "val",
            ],
        )
        assert res.exit_code == 0, res.output
        assert "rerank-grid/fair__strength=" in res.output, res.output

    def test_run_file_task_id_and_metadata_untouched_by_other_evaluations(self, default_run):
        from mars_rec.simulation.training import run_evaluate
        from mars_rec.utils.files import get_metadata_path

        with open(get_metadata_path(default_run.task_dir)) as f:
            before = json.load(f)["ranking_metrics"]
        run_evaluate(
            default_run.task_dir,
            reranker=f"{MODULE}.ContextRecorder",
            rerank_depth=8,
            eval_name="rec-ks",
            ks=[1, 3],
            exposure_k=3,
        )
        with open(os.path.join(default_run.task_dir, "eval", "rec-ks", "metrics.json")) as f:
            metrics = json.load(f)["ranking_metrics"]
        assert "ndcg@3" in metrics and "ndcg@10" not in metrics
        with open(get_metadata_path(default_run.task_dir)) as f:
            assert json.load(f)["ranking_metrics"] == before

    @pytest.mark.parametrize(
        "extra, message",
        [(["--ks", "1,x"], "comma-separated"), (["--ks", "1,5", "--exposure-k", "10"], "must be one of ranking_ks")],
    )
    def test_cli_errors(self, default_run, extra, message):
        res = CliRunner().invoke(
            cli_mod.cli, ["evaluate", "--model-dir", default_run.task_dir, "--ranking-metrics", "--name", "x", *extra]
        )
        assert res.exit_code != 0 and message in res.output, res.output
