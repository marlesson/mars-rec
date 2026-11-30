"""Tests for ``mars_rec.data.negative_sampling`` and ``InteractionsWithNegativeSamplingDataset``.

Byte-for-byte compatibility with the original per-class implementations is
covered by ``tests/test_negative_sampler_parity.py``; this module covers what
the refactor adds or fixes.
"""

from __future__ import annotations

import pickle
import random

import numpy as np
import pytest
import torch

from mars_rec.data import dataset as D
from mars_rec.data import negative_sampling as NS
from mars_rec.meta_config import Column, IOType
from tests._fixtures import negative_sampler_cases as C

N_ITEMS_TOTAL = 3 + C.N_ITEMS
GENRES = {"genre": np.eye(N_ITEMS_TOTAL, dtype=np.float32)}  # item i's metadata is one-hot(i)


def _seed(s=0):
    np.random.seed(s)
    random.seed(s)
    torch.manual_seed(s)


def _meta_config(**overrides):
    config = C._config(**overrides)
    config.metadata_columns = [Column("genre", IOType.FLOAT_ARRAY)]
    return config


class _GenreCheckingScorer(torch.nn.Module):
    """DNS scorer that fails when a candidate is scored with another item's metadata."""

    def forward(self, user_id, item_id, genre):
        assert torch.equal(genre.argmax(dim=1), item_id), "candidate scored with another item's metadata"
        return ((item_id * 7 + user_id * 3) % 11).float()


def _dns(ds):
    ds.set_model(_GenreCheckingScorer())
    return ds


META_BUILDERS = {
    "uniform": lambda tmp: D.InteractionsWithNegativeItemGenerationDataset(
        C._df(), GENRES, _meta_config(), C._index_mapping(), negative_proportion=0.5
    ),
    "available_items": lambda tmp: D.InteractionsWithNegativeItemGenerationByAvailableItemsDataset(
        C._df(), GENRES, _meta_config(available_items_column_name="available_items"), C._index_mapping(), 0.5
    ),
    "popularity": lambda tmp: D.InteractionsWithPopularityBasedNegativeSamplingDataset(
        C._df(), GENRES, _meta_config(), C._index_mapping(), 0.5
    ),
    "hard_mining": lambda tmp: D.InteractionsWithHardNegativeMiningDataset(
        C._df(), GENRES, _meta_config(), C._index_mapping(), 0.5
    ),
    "in_batch_random": lambda tmp: D.InteractionsWithInBatchNegativesDataset(
        C._df(), GENRES, _meta_config(), C._index_mapping(), include_random_negatives=True
    ),
    "time_aware": lambda tmp: D.InteractionsWithTimeAwareNegativeSamplingDataset(
        C._df(), GENRES, _meta_config(timestamp_column_name="timestamp"), C._index_mapping(), 0.5
    ),
    "curriculum": lambda tmp: D.InteractionsWithCurriculumNegativeSamplingDataset(
        C._df(), GENRES, _meta_config(), C._index_mapping(), 0.5
    ),
    "embedding_hard": lambda tmp: D.InteractionsWithEmbeddingHardNegativeDataset(
        C._df(), GENRES, _meta_config(), C._index_mapping(), 0.5, neighbors_path=C._neighbors_path(tmp)
    ),
    "candidate_provider": lambda tmp: D.InteractionsWithCandidateProviderNegativeDataset(
        C._df(),
        GENRES,
        C._provider_config(metadata_columns=[Column("genre", IOType.FLOAT_ARRAY)]),
        C._index_mapping(),
        0.5,
    ),
    "dns": lambda tmp: _dns(
        D.InteractionsWithDynamicNegativeMiningDataset(C._df(), GENRES, _meta_config(), C._index_mapping(), 0.5)
    ),
    "dns_candidate_provider": lambda tmp: _dns(
        D.InteractionsWithDynamicNegativeMiningCandidateProviderDataset(
            C._df(),
            GENRES,
            C._provider_config(metadata_columns=[Column("genre", IOType.FLOAT_ARRAY)]),
            C._index_mapping(),
            0.5,
        )
    ),
    "mixed_dns_uniform": lambda tmp: _dns(
        D.InteractionsWithMixedDnsUniformDataset(C._df(), GENRES, _meta_config(), C._index_mapping(), 0.5)
    ),
    "mixed_hard": lambda tmp: D.InteractionsWithMixedHardNegativeDataset(
        C._df(), GENRES, _meta_config(), C._index_mapping(), 0.5, neighbors_path=C._neighbors_path(tmp)
    ),
}


@pytest.mark.parametrize("name", sorted(META_BUILDERS))
def test_negatives_carry_their_own_item_metadata(name, tmp_path):
    """Every strategy re-reads the metadata of the sampled item.

    Before the refactor only the uniform sampler did; the others labelled
    rows "item X with the metadata of positive item Y" as negatives, and DNS
    scored candidates with the positive's metadata.
    """
    ds = META_BUILDERS[name](str(tmp_path))
    _seed()
    (user, item, genre), output = ds[list(range(len(ds)))]
    output = output[0] if isinstance(output, tuple) else output
    assert (output == 0).any()
    np.testing.assert_array_equal(genre.argmax(axis=1), item)


# ---------------------------------------------------------------------------
# Generic dataset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shortcut, sampler",
    [
        ("uniform", NS.UniformNegativeSampler()),
        ("popularity", NS.PopularityNegativeSampler(smoothing_factor=0.5)),
        ("hard_mining", NS.HardNegativeColumnSampler(hard_negative_ratio=0.5)),
    ],
)
def test_generic_dataset_matches_its_shortcut(shortcut, sampler, tmp_path):
    generic = D.InteractionsWithNegativeSamplingDataset(
        C._df(), None, C._config(), C._index_mapping(), negative_proportion=0.5, sampler=sampler
    )
    assert C.record(generic) == C.record(C.CASES[shortcut](str(tmp_path)))


def test_each_dataset_gets_its_own_sampler():
    sampler = NS.DynamicNegativeSampler(candidates_per_slot=2)
    train = D.InteractionsWithNegativeSamplingDataset(
        C._df(), None, C._config(), C._index_mapping(), 0.5, sampler=sampler
    )
    val = D.InteractionsWithNegativeSamplingDataset(
        C._df(), None, C._config(), C._index_mapping(), 0.5, sampler=sampler
    )
    assert train.sampler is not sampler and train.sampler is not val.sampler
    train.set_model(C._Scorer())
    train[list(range(len(train)))]
    assert train._step_counter == 1 and val._step_counter == 0 and val._model is None
    assert (
        train.needs_model
        and not D.InteractionsWithNegativeItemGenerationDataset(
            C._df(), None, C._config(), C._index_mapping()
        ).needs_model
    )


def test_sampler_attributes_are_readable_on_the_dataset():
    ds = C.CASES["hard_mining"]("")
    assert ds._hard_negative_ratio == 0.5  # lives on the sampler
    with pytest.raises(AttributeError, match="no attribute 'does_not_exist'"):
        ds.does_not_exist


def test_dataset_pickles_with_its_sampler():
    """DataLoader workers under ``spawn`` receive a pickled copy of the dataset."""
    from tests._fixtures.dummy_project import DummyPrep

    config = C._config(prepare_data_frames_task=DummyPrep, dataset_class=D.InteractionsDataset)  # no MagicMock
    ds = D.InteractionsWithPopularityBasedNegativeSamplingDataset(C._df(), None, config, C._index_mapping(), 0.5)
    clone = pickle.loads(pickle.dumps(ds))
    assert clone.sampler is not ds.sampler and clone.sampler.dataset is clone
    assert C.record(clone) == C.record(ds)


def test_custom_sampler():
    class FirstItem(NS.NegativeSampler):
        def setup(self, data_frame):
            self.item = int(min(C.ITEMS))

        def sample(self, context_rows, original_items, negative_input):
            return np.full(len(original_items), self.item, dtype=np.int64)

    ds = D.InteractionsWithNegativeSamplingDataset(
        C._df(), GENRES, _meta_config(), C._index_mapping(), 0.5, sampler=FirstItem()
    )
    (_, item, genre), output = ds[list(range(C.N_ROWS, len(ds)))]
    assert (item == min(C.ITEMS)).all() and (output == 0).all()
    assert (genre.argmax(axis=1) == min(C.ITEMS)).all()


# ---------------------------------------------------------------------------
# MixtureNegativeSampler
# ---------------------------------------------------------------------------


class _Constant(NS.NegativeSampler):
    def __init__(self, item):
        self.item = item
        self.epochs = []

    def sample(self, context_rows, original_items, negative_input):
        return np.full(len(original_items), self.item, dtype=np.int64)

    def set_epoch(self, epoch):
        self.epochs.append(epoch)


def _mixture_dataset(components, n_rows_negative=0.9):
    return D.InteractionsWithNegativeSamplingDataset(
        C._df(), None, C._config(), C._index_mapping(), n_rows_negative, sampler=NS.MixtureNegativeSampler(components)
    )


def test_mixture_fills_slots_by_weight():
    ds = _mixture_dataset([(_Constant(3), 3.0), (_Constant(4), 1.0)])
    _seed()
    (_, item), output = ds[list(range(C.N_ROWS, len(ds)))]
    share = (item == 3).mean()
    assert set(item.tolist()) == {3, 4} and 0.6 < share < 0.9  # expected 0.75


def test_mixture_forwards_epoch_and_model():
    ds = _mixture_dataset([(_Constant(3), 1.0), (NS.DynamicNegativeSampler(), 1.0)])
    assert ds.needs_model
    ds.set_epoch(4)
    assert ds.sampler.components[0].epochs == [4]
    ds.set_model(C._Scorer())
    assert ds.sampler.components[1]._model is not None


@pytest.mark.parametrize(
    "components, match",
    [
        ([], "at least one"),
        ([(_Constant(3), 0.0)], "positive sum"),
        ([(_Constant(3), -1.0), (_Constant(4), 2.0)], ">= 0"),
        ([(NS.AvailableItemsNegativeSampler(), 1.0)], "cannot be mixed"),
    ],
)
def test_mixture_rejects(components, match):
    with pytest.raises(ValueError, match=match):
        NS.MixtureNegativeSampler(components)


# ---------------------------------------------------------------------------
# Training integration
# ---------------------------------------------------------------------------


@pytest.fixture
def training_env(tmp_path, monkeypatch):
    import luigi

    luigi.task_register.Register.clear_instance_cache()
    monkeypatch.setenv("MARS_TEST_DATASET_DIR", str(tmp_path / "ds"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _project(monkeypatch, dataset_class, **extra):
    from tests._fixtures import dummy_project

    config = dummy_project.ProjectConfig(
        base_dir="/tmp/neg",
        prepare_data_frames_task=dummy_project.DummyPrep,
        dataset_class=dataset_class,
        user_column=Column("user_id", IOType.INDEXABLE),
        item_column=Column("item_id", IOType.INDEXABLE),
        other_input_columns=[],
        output_column=Column("label", IOType.NUMBER),
        dataset_extra_params=extra,
    )
    monkeypatch.setattr(dummy_project, "neg_project_config", config, raising=False)
    return "tests._fixtures.dummy_project.neg_project_config"


def test_curriculum_epoch_advances_during_training(training_env, monkeypatch):
    """The curriculum used to stay at epoch 0: nothing called set_epoch."""
    from tests._fixtures.regression import build_training_task

    seen = []
    original = NS.CurriculumNegativeSampler.set_epoch

    def spy(self, epoch):
        seen.append(epoch)
        original(self, epoch)

    monkeypatch.setattr(NS.CurriculumNegativeSampler, "set_epoch", spy)
    project = _project(
        monkeypatch,
        D.InteractionsWithNegativeSamplingDataset,
        sampler=NS.CurriculumNegativeSampler(total_epochs=3, warmup_epochs=1),
    )
    task = build_training_task(project=project, epochs=3, early_stopping_patience=100, negative_proportion=0.5)
    task.requires().run()
    task.run()
    assert seen == [0, 1, 2]


@pytest.mark.parametrize(
    "sampler, has_dns_callback",
    [(NS.UniformNegativeSampler(), False), (NS.DynamicNegativeSampler(candidates_per_slot=2), True)],
)
def test_dns_callback_only_when_the_sampler_needs_the_model(training_env, monkeypatch, sampler, has_dns_callback):
    from mars_rec.torch.callbacks import DynamicNegativeMiningCallback, NegativeSamplerEpochCallback
    from tests._fixtures.regression import build_training_task

    project = _project(monkeypatch, D.InteractionsWithNegativeSamplingDataset, sampler=sampler)
    task = build_training_task(project=project, epochs=1, negative_proportion=0.5)
    task.requires().run()
    callbacks = [type(c) for c in task._get_callbacks()]
    assert (DynamicNegativeMiningCallback in callbacks) is has_dns_callback
    assert NegativeSamplerEpochCallback in callbacks
