"""Factorised scoring protocol (``encode_query`` / ``score_matrix``, issue #53)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from mars_rec.model.abstract import RecommenderModule, has_factorized_scoring
from mars_rec.model.contract import ModelContractError, check_factorized_scoring
from mars_rec.utils.files import get_eval_dir, get_metadata_path, get_test_set_predictions_path

SYNTHETIC = dict(
    project="examples.synthetic.config.synthetic",
    recommender_module_class="examples.synthetic.model.SyntheticMF",
    recommender_extra_params={"n_factors": 8},
    epochs=2,
    batch_size=256,
    learning_rate=0.01,
    loss_function="bce_logits",
    negative_proportion=0.5,
    test_size=0.1,
    val_size=0.1,
    dataset_split_method="time",
    test_split_type="time",
    metrics=["loss"],
    ranking_metrics=True,
    device="cpu",
    seed=42,
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """The synthetic example trained twice: factorised (default) and expanded ranking."""
    import os

    import luigi

    from mars_rec.simulation.training import SupervisedModelTraining

    cwd = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("factorized"))  # the example writes its data under ./output
    try:
        tasks = {}
        for mode in ("auto", "expand"):
            luigi.task_register.Register.clear_instance_cache()
            tasks[mode] = SupervisedModelTraining(**SYNTHETIC, ranking_scoring=mode)
            assert luigi.build([tasks[mode]], local_scheduler=True, log_level="ERROR")
        yield tasks
    finally:
        os.chdir(cwd)


def _metadata(task):
    with open(get_metadata_path(task.task_dir)) as f:
        return json.load(f)


class TestParityWithExpandedRows:
    def test_same_ranking_metrics_and_predictions(self, trained):
        fast, slow = _metadata(trained["auto"]), _metadata(trained["expand"])
        assert fast["ranking_metrics"] == pytest.approx(slow["ranking_metrics"], abs=1e-6)
        assert fast["ranking_baseline"] == slow["ranking_baseline"]
        preds = [
            pd.read_csv(get_test_set_predictions_path(get_eval_dir(trained[m].task_dir))) for m in ("auto", "expand")
        ]
        pd.testing.assert_series_equal(preds[0]["sorted_actions"], preds[1]["sorted_actions"])

    def test_scores_match_forward(self, trained):
        from mars_rec.inference import score_candidates_bce, score_candidates_factorized

        task = trained["auto"]
        queries, rows, provider, _ = task._prepare_ranking_queries(task.test_data_frame, 50, "test", "x")
        model = task._get_cached_trained_module().eval()
        common = dict(
            df_processed=rows,
            project_config=task.project_config,
            index_mapping=task.index_mapping,
            full_catalog=task._full_catalog_idx(),
            show_progress=False,
        )
        fast, cand_fast = score_candidates_factorized(model, batch_size=7, item_chunk_size=33, **common)
        slow, cand_slow = score_candidates_bce(model, **common)
        assert len(fast) == len(slow) == len(rows)
        for a, b, ca, cb in zip(fast, slow, cand_fast, cand_slow):
            np.testing.assert_array_equal(ca, cb)
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

    def test_candidate_provider_subsets(self, trained):
        from mars_rec.inference import score_candidates_bce, score_candidates_factorized

        class EveryThird:
            name = "every_third"

            def get_candidates(self, row, full_catalog):
                return full_catalog[int(row["user_id"]) % 3 :: 3]

        task = trained["auto"]
        _, rows, _, _ = task._prepare_ranking_queries(task.test_data_frame, 20, "test", "x")
        model = task._get_cached_trained_module().eval()
        common = dict(
            df_processed=rows,
            project_config=task.project_config,
            index_mapping=task.index_mapping,
            full_catalog=task._full_catalog_idx(),
            candidate_provider=EveryThird(),
            show_progress=False,
        )
        fast, cand_fast = score_candidates_factorized(model, batch_size=8, **common)
        slow, cand_slow = score_candidates_bce(model, **common)
        for a, b, ca, cb in zip(fast, slow, cand_fast, cand_slow):
            np.testing.assert_array_equal(ca, cb)
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

    def test_validation_ranking_uses_the_fast_path(self, trained, monkeypatch):
        import mars_rec.inference as inference

        task = trained["auto"]
        calls = []
        monkeypatch.setattr(inference, "score_candidates_bce", lambda *a, **k: calls.append("bce"))
        original = inference.score_candidates_factorized
        monkeypatch.setattr(
            inference,
            "score_candidates_factorized",
            lambda *a, **k: calls.append("factorized") or original(*a, **k),
        )
        task._validation_ranking_metrics(task._get_cached_trained_module())
        assert calls == ["factorized"]


class TestDispatch:
    def test_ranking_scoring_is_id_neutral_at_default(self, trained):
        from mars_rec.simulation.training import SupervisedModelTraining

        assert trained["auto"].task_id == SupervisedModelTraining(**SYNTHETIC).task_id
        assert trained["expand"].task_id != trained["auto"].task_id

    def test_expand_and_candidate_feature_rewrites_fall_back(self, trained, monkeypatch, caplog):
        task, model = trained["auto"], trained["auto"]._get_cached_trained_module()
        assert task._use_factorized_scoring(model)
        assert not trained["expand"]._use_factorized_scoring(model)
        monkeypatch.setattr(task.project_config, "dataset_extra_params", {"candidate_feature_lookup": {"x": "y"}})
        monkeypatch.setattr(task, "_logged_ranking_scoring", False)
        with caplog.at_level("INFO", logger="mars_rec.simulation.training"):
            assert not task._use_factorized_scoring(model)
        assert "candidate_feature_lookup" in caplog.text

    def test_models_without_the_protocol(self, trained):
        assert not trained["auto"]._use_factorized_scoring(nn.Linear(2, 1))

    def test_predict_ranks_the_catalogue(self, trained, tmp_path):
        from mars_rec.inference import run_inference

        task = trained["auto"]
        data = tmp_path / "rows.csv"
        pd.read_csv(task.requires().output()[2].path).head(5).to_csv(data, index=False)
        result = run_inference(str(task.task_dir), str(data), output_path=str(tmp_path / "r.json"), k=7)
        assert len(result["top_k"]) == 5
        for items in result["top_k"]:
            assert len(items) == 7 and len(set(items)) == 7

    def test_predict_reranks_the_catalogue_ranking(self, trained, tmp_path):
        from mars_rec.inference import run_inference

        task = trained["auto"]
        data = tmp_path / "rows.csv"
        pd.read_csv(task.requires().output()[2].path).head(5).to_csv(data, index=False)
        plain = run_inference(str(task.task_dir), str(data), output_path=str(tmp_path / "p.json"), k=5)
        same = run_inference(
            str(task.task_dir),
            str(data),
            output_path=str(tmp_path / "i.json"),
            k=5,
            reranker="mars_rec.reranking.IdentityReranker",
            rerank_depth=20,
        )
        assert same["top_k"] == plain["top_k"]
        assert same["reranker"]["depth"] == 20


# ---------------------------------------------------------------------------
# Contract check
# ---------------------------------------------------------------------------


class _MF(RecommenderModule):
    def __init__(self, leak_item=False, wrong_bias=False, wrong_shape=False):
        nn.Module.__init__(self)
        torch.manual_seed(0)
        self.u, self.i = nn.Embedding(10, 3), nn.Embedding(10, 3)
        self.leak_item, self.wrong_bias, self.wrong_shape = leak_item, wrong_bias, wrong_shape

    def forward(self, users, items):
        return (self.u(users) * self.i(items)).sum(-1) + 0.5

    def encode_query(self, users, items):
        q = self.u(users)
        return q * (1 + items[:, None] * 0.1) if self.leak_item else q

    def score_matrix(self, query, items):
        s = query @ self.i(items).T + (0.0 if self.wrong_bias else 0.5)
        return s[:, :1] if self.wrong_shape else s


BATCH = (torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6, 7, 5]))


def test_contract_accepts_a_correct_model():
    assert has_factorized_scoring(_MF())
    check_factorized_scoring(_MF(), BATCH, item_input_index=1)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"wrong_bias": True}, "does not match forward"),
        ({"leak_item": True}, "does not match forward"),  # caught by scoring rows against other items
        ({"wrong_shape": True}, r"expected shape \(4, 3\)"),
    ],
)
def test_contract_rejects(kwargs, match):
    with pytest.raises(ModelContractError, match=match):
        check_factorized_scoring(_MF(**kwargs), BATCH, item_input_index=1)


def test_contract_runs_before_training(trained, monkeypatch):
    """``validate_model`` fails fast on a model whose factorised scores differ from forward()."""
    task = trained["auto"]
    model = task.create_module()
    monkeypatch.setattr(type(model), "score_matrix", lambda self, q, items: torch.zeros(len(q), len(items)))
    with pytest.raises(ModelContractError, match="does not match forward"):
        task.validate_model(model)
