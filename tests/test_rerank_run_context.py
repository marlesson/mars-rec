"""Rerankers with access to the run: task dir, model, query inputs, validation reference (issue #87)."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import torch

from mars_rec.evaluation import RankingQueries  # noqa: F401  (import check: evaluation exposes the hook)
from mars_rec.reranking import (
    IdentityReranker,
    RerankConfig,
    RerankContext,
    RerankQuery,
    Reranker,
    expand_reranker_grid,
    rerank_queries,
    resolve_task_dir,
)

MODULE = __name__


class RescoringReranker(Reranker):
    """Re-scores every query with the model on its inputs; keeps the model order."""

    needs_model = True
    needs_inputs = True
    seen: list = []

    def rerank(self, query: RerankQuery, n: int) -> np.ndarray:
        model = self.context.model
        with torch.no_grad():
            encoded = model.encode_query(*query.inputs)
            items = torch.as_tensor(query.candidates, device=encoded.device)
            rescored = model.score_matrix(encoded, items)[0].cpu().numpy()
        RescoringReranker.seen.append(
            (self.context.task_dir, float(np.max(np.abs(rescored - query.scores))), len(query.inputs))
        )
        return np.arange(min(n, len(query.candidates)))


class ReferenceReranker(Reranker):
    """Records the validation reference it receives (and the ``path`` parameter)."""

    needs_validation_reference = True
    seen: list = []

    def __init__(self, path: str = "", strength: float = 0.0):
        self.path = path
        self.strength = strength

    def reset(self, context: RerankContext) -> None:
        super().reset(context)
        ReferenceReranker.seen.append((dict(context.reference_group_shares), self.path, context.task_dir))

    def rerank(self, query: RerankQuery, n: int) -> np.ndarray:
        return np.arange(min(n, len(query.candidates)))


@pytest.fixture(autouse=True)
def _clear_records():
    RescoringReranker.seen = []
    ReferenceReranker.seen = []


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    import luigi

    from tests._fixtures.regression import build_training_task

    tmp = tmp_path_factory.mktemp("rerank_context")
    mp = pytest.MonkeyPatch()
    mp.setenv("MARS_TEST_DATASET_DIR", str(tmp / "ds"))
    mp.chdir(tmp)
    luigi.task_register.Register.clear_instance_cache()
    task = build_training_task(
        project="tests._fixtures.rerank_project.rerank_project_config",
        recommender_module_class="examples.synthetic.model.SyntheticMF",  # factorised protocol
        recommender_extra_params={"n_factors": 4},
        ranking_metrics=True,
        ranking_item_group_column="genre",
    )
    task.requires().run()
    task.run()
    yield task
    mp.undo()


class TestModelAndInputs:
    def test_evaluate_rescoring_reproduces_the_scores(self, trained):
        from mars_rec.simulation.training import run_evaluate

        run_evaluate(trained.task_dir, reranker=f"{MODULE}.RescoringReranker", rerank_depth=8, eval_name="rescore")
        seen = RescoringReranker.seen
        assert seen, "the reranker was not called"
        assert {s[0] for s in seen} == {trained.task_dir}
        assert max(s[1] for s in seen) < 1e-5  # the same inputs evaluate() scored
        assert {s[2] for s in seen} == {2}  # user_id, item_id (forward order)

    def test_rerank_grid(self, trained):
        from mars_rec.simulation.training import run_rerank_grid

        configs = [RerankConfig("rescore", "rescore", f"{MODULE}.RescoringReranker")]
        run_rerank_grid(trained.task_dir, configs, rerank_depth=8, eval_name="grid-rescore")
        assert RescoringReranker.seen and max(s[1] for s in RescoringReranker.seen) < 1e-5

    def test_predict(self, trained, tmp_path):
        from mars_rec.inference import run_inference

        data = tmp_path / "rows.csv"
        pd.read_csv(trained.test_data_frame_path).head(5).to_csv(data, index=False)
        result = run_inference(
            trained.task_dir,
            str(data),
            output_path=str(tmp_path / "out.json"),
            k=3,
            reranker=f"{MODULE}.RescoringReranker",
            rerank_depth=8,
        )
        assert len(result["top_k"]) == 5
        seen = RescoringReranker.seen
        assert len(seen) == 5 and {s[0] for s in seen} == {trained.task_dir}
        assert max(s[1] for s in seen) < 1e-5

    def test_default_path_carries_nothing(self, trained):
        context = trained._rerank_context(IdentityReranker())
        assert context.task_dir == trained.task_dir
        assert context.model is None and context.query_inputs is None and context.reference_group_shares is None

    def test_missing_needs_fail_early(self):
        query = RerankQuery(candidates=np.arange(3), scores=np.zeros(3))
        from mars_rec.evaluation import _check_rerank_needs

        with pytest.raises(ValueError, match="needs model, query_inputs"):
            _check_rerank_needs(RescoringReranker(), RerankContext(n_items=3))
        assert len(rerank_queries(IdentityReranker(), [query], 2, RerankContext(n_items=3))[0]) == 2


class TestValidationReference:
    def test_grid_reference_is_the_plain_validation_ranking(self, trained):
        from mars_rec.simulation.training import SupervisedModelTraining, run_rerank_grid

        calls = []
        original = SupervisedModelTraining._score_ranking_queries
        mp = pytest.MonkeyPatch()
        mp.setattr(
            SupervisedModelTraining,
            "_score_ranking_queries",
            lambda self, *a, **k: calls.append(1) or original(self, *a, **k),
        )
        grid = {
            "rerankers": [
                {
                    "reranker": f"{MODULE}.ReferenceReranker",
                    "name": "ref",
                    "params": {"strength": [0.0, 1.0], "path": "${task_dir}"},
                }
            ]
        }
        try:
            out = run_rerank_grid(trained.task_dir, grid, rerank_depth=8, eval_name="grid-ref")
        finally:
            mp.undo()
        assert len(calls) == 2  # val + test: the reference reuses the identity's validation pass
        summary = out["summary"]
        plain_val = summary[(summary["split"] == "val") & (summary["config"] == "identity")].iloc[0]
        expected = {g: plain_val[f"group_share_{g}@10"] for g in ("a", "b")}
        assert len(ReferenceReranker.seen) == 4  # 2 configurations x 2 splits
        for shares, path, task_dir in ReferenceReranker.seen:
            assert shares == pytest.approx(expected)  # validation values, also when re-ranking test
            assert path == task_dir == trained.task_dir  # ${task_dir} resolved per run
        assert not any(trained.task_dir in name for name in summary["config"])  # names stay run-independent

    def test_evaluate_on_test_uses_validation(self, trained):
        from mars_rec.simulation.training import run_evaluate, run_rerank_grid

        run_evaluate(
            trained.task_dir,
            reranker=f"{MODULE}.ReferenceReranker",
            reranker_params={"path": "${task_dir}/x"},
            rerank_depth=8,
            eval_name="ref-test",
        )
        ((shares, path, _),) = ReferenceReranker.seen
        assert path == os.path.join(trained.task_dir, "x")
        val = run_rerank_grid(
            trained.task_dir,
            [RerankConfig("identity", "identity", "mars_rec.reranking.IdentityReranker")],
            splits=("val",),
            rerank_depth=8,
            eval_name="plain-val",
        )["summary"].iloc[0]
        assert shares == pytest.approx({g: val[f"group_share_{g}@10"] for g in ("a", "b")})

    def test_needs_item_groups(self, trained, monkeypatch):
        monkeypatch.setattr(trained, "ranking_item_group_column", None)
        monkeypatch.setattr(trained, "_val_reference_cache", {}, raising=False)
        if hasattr(trained, "_cached_item_groups"):
            monkeypatch.delattr(trained, "_cached_item_groups")
        with pytest.raises(ValueError, match="ranking_item_group_column"):
            trained._rerank_context(ReferenceReranker())


class TestTaskDirPlaceholder:
    def test_resolve(self):
        params = {"a": "${task_dir}", "b": ["${task_dir}/m.pt", 3], "c": {"d": "x"}}
        assert resolve_task_dir(params, "/runs/r1") == {"a": "/runs/r1", "b": ["/runs/r1/m.pt", 3], "c": {"d": "x"}}
        assert resolve_task_dir({"a": 1}, None) == {"a": 1}
        with pytest.raises(ValueError, match="outside a run"):
            resolve_task_dir({"a": "${task_dir}"}, None)

    def test_config_build(self):
        (config,) = expand_reranker_grid(
            {
                "rerankers": [
                    {"reranker": f"{MODULE}.ReferenceReranker", "name": "ref", "params": {"path": "${task_dir}"}}
                ]
            },
            include_identity=False,
        )
        assert config.build(task_dir="/runs/r2").path == "/runs/r2"
        assert config.params["path"] == "${task_dir}"
