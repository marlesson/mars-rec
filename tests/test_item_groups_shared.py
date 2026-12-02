"""One item-column reader and one group parser for the evaluation and the rerankers (issue #78)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mars_rec.evaluation import ItemGroups, parse_group_labels
from mars_rec.reranking import ExposureControllerReranker, RerankContext, RerankQuery


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, labels",
    [
        (None, []),
        (float("nan"), []),
        ("SciFi", ["SciFi"]),
        (3, ["3"]),
        (["SciFi", "Horror"], ["SciFi", "Horror"]),
        ("['SciFi', 'Horror', 'SciFi']", ["SciFi", "Horror"]),
        (np.array(["a", "b"]), ["a", "b"]),
        ("[not python", ["[not python"]),
    ],
)
def test_parse_group_labels(value, labels):
    assert parse_group_labels(value) == labels


def test_from_values_multi_label_and_catalog_target():
    values = [None, None, None, "['a', 'b']", "a", ["b"], None]
    groups = ItemGroups.from_values(values, target="catalog", catalog=np.arange(3, 7))
    assert groups.labels == ["a", "b"]
    np.testing.assert_array_equal(groups.membership[3:], [[1, 1], [1, 0], [0, 1], [0, 0]])
    np.testing.assert_allclose(groups.target, [0.5, 0.5])
    with pytest.raises(ValueError, match="no item has a group"):
        ItemGroups.from_values([None, float("nan")])


# ---------------------------------------------------------------------------
# Multi-label exposure controller
# ---------------------------------------------------------------------------


def _context(values):
    return RerankContext(n_items=len(values), item_attributes={"g": np.array(values, dtype=object)})


class TestController:
    def test_multi_label_values_do_not_crash_and_labels_match(self):
        values = [None, None, None, ["x", "y"], ["x"], ["y"], ["z"]]
        reranker = ExposureControllerReranker("g", target="catalog")
        context = _context(values)
        reranker.reset(context)
        reference = ItemGroups.from_values(values, target="catalog", catalog=np.arange(len(values)))
        assert reranker._labels == reference.labels == ["x", "y", "z"]
        np.testing.assert_allclose(reranker._target, reference.target)

    def test_multi_label_item_counts_for_each_group(self):
        reranker = ExposureControllerReranker("g")
        reranker.reset(_context([None, None, None, ["x", "y"], ["z"]]))
        reranker.observe(np.array([3, 4]))
        np.testing.assert_allclose(reranker._exposure, [1.0, 1.0, 1 / np.log2(3)])

    def test_boost_mean_or_max(self):
        values = [None, None, None, ["x", "y"]]
        for aggregate, expected in (("mean", 0.0), ("max", 0.5)):
            reranker = ExposureControllerReranker("g", group_aggregate=aggregate)
            reranker.reset(_context(values))
            reranker._exposure = np.array([0.0, 1.0])  # x under-served (+0.5), y over-served (-0.5)
            assert reranker._boost(np.array([3]))[0] == pytest.approx(expected)
        with pytest.raises(ValueError, match="group_aggregate"):
            ExposureControllerReranker("g", group_aggregate="sum")

    def test_single_label_behaviour_unchanged(self):
        """Same ranking as the single-label controller: an under-served group moves up."""
        reranker = ExposureControllerReranker("g", strength=5.0)
        reranker.reset(_context([None, None, None, "a", "a", "b"]))
        reranker.observe(np.array([3, 4]))
        query = RerankQuery(candidates=np.array([3, 4, 5]), scores=np.array([0.9, 0.8, 0.1]))
        assert reranker.rerank(query, 3).tolist()[0] == 2

    def test_bad_target(self):
        with pytest.raises(ValueError, match="target must be"):
            ExposureControllerReranker("g", target="zipf").reset(_context([None, None, None, "a"]))


# ---------------------------------------------------------------------------
# Training integration: the same reader / parser on both sides
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    import luigi

    from tests._fixtures.regression import build_training_task

    tmp = tmp_path_factory.mktemp("item_groups")
    mp = pytest.MonkeyPatch()
    mp.setenv("MARS_TEST_DATASET_DIR", str(tmp / "ds"))
    mp.chdir(tmp)
    luigi.task_register.Register.clear_instance_cache()
    task = build_training_task(
        project="tests._fixtures.grouped_project.grouped_project_config",
        ranking_metrics=True,
        ranking_item_group_column="item_tags",
        ranking_group_target="catalog",
    )
    task.requires().run()
    task.run()
    yield task
    mp.undo()


@pytest.mark.parametrize("column", ["item_group", "item_tags"])
def test_reranker_and_evaluation_share_labels_and_target(trained, column):
    reranker = ExposureControllerReranker(column, target="catalog")
    reranker.reset(trained._rerank_context(reranker))
    values = trained._read_item_values([column])[column]
    groups = ItemGroups.from_values(values, target="catalog", catalog=trained._full_catalog_idx())
    assert reranker._labels == groups.labels
    np.testing.assert_allclose(reranker._target, groups.target)
    np.testing.assert_array_equal(reranker._membership, groups.membership)
    if column == "item_tags":
        evaluation = trained._ranking_item_groups()
        assert evaluation.labels == groups.labels == ["even", "odd", "top"]
        np.testing.assert_allclose(evaluation.target, groups.target)


def test_list_of_strings_column_in_a_reranker_grid(trained):
    from mars_rec.simulation.training import run_rerank_grid

    grid = {
        "reranker": "mars_rec.reranking.ExposureControllerReranker",
        "name": "fair",
        "params": {"group_column": "item_tags", "strength": [1.0, 5.0]},
    }
    summary = run_rerank_grid(trained.task_dir, grid, splits=("test",), rerank_depth=8)["summary"]
    assert summary["config"].tolist() == ["identity", "fair__strength=1", "fair__strength=5"]
    assert "exposure_tv@10" in summary.columns


def test_numeric_lists_stay_float_arrays(trained, tmp_path, monkeypatch):
    """Embedding columns for MMRReranker still load as float vectors; string lists stay lists."""
    from mars_rec.simulation.training import SupervisedModelTraining

    path = tmp_path / "meta.csv"
    pd.DataFrame({"item_id": ["i0", "i1"], "vec": ["[0.5, 1]", "[1, 0]"], "tags": ["['a']", "['a', 'b']"]}).to_csv(
        path, index=False
    )
    monkeypatch.setattr(SupervisedModelTraining, "metadata_data_frame_path", property(lambda self: str(path)))
    attrs = trained._item_attributes(["vec", "tags"])
    i0, i1 = (trained.index_mapping["item_id"][i] for i in ("i0", "i1"))
    assert attrs["vec"][i0].dtype == np.float64
    np.testing.assert_allclose(attrs["vec"][i0], [0.5, 1.0])
    assert attrs["tags"][i1] == ["a", "b"]


def test_metadata_only_column_feeds_evaluation_and_reranker(trained, tmp_path, monkeypatch):
    from mars_rec.simulation.training import SupervisedModelTraining

    path = tmp_path / "meta.csv"
    studios = {f"i{n}": ("A" if n < 4 else "B") for n in range(12)}
    pd.DataFrame({"item_id": list(studios), "studio": list(studios.values())}).to_csv(path, index=False)
    monkeypatch.setattr(SupervisedModelTraining, "metadata_data_frame_path", property(lambda self: str(path)))
    monkeypatch.setattr(trained, "ranking_item_group_column", "studio")
    monkeypatch.delattr(trained, "_cached_item_groups", raising=False)

    evaluation = trained._ranking_item_groups()
    reranker = ExposureControllerReranker("studio", target="catalog")
    reranker.reset(trained._rerank_context(reranker))
    assert evaluation.labels == reranker._labels == ["A", "B"]
    np.testing.assert_allclose(evaluation.target, reranker._target)
    np.testing.assert_allclose(evaluation.target, [1 / 3, 2 / 3])


def test_missing_column_everywhere(trained, monkeypatch):
    monkeypatch.setattr(trained, "ranking_item_group_column", "nope")
    monkeypatch.delattr(trained, "_cached_item_groups", raising=False)
    with pytest.raises(ValueError, match="is not a column"):
        trained._ranking_item_groups()
