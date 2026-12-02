"""Every negative-sampling dataset class, built on one shared toy project.

Used to record ``negative_sampler_golden.json`` (``python -m
tests._fixtures.negative_sampler_cases``) and by
``tests/test_negative_sampler_parity.py``, which asserts that each case still
returns exactly the recorded batches. The golden file was recorded before the
samplers were refactored, so it pins the original behaviour, random draws
included.
"""

from __future__ import annotations

import json
import os
import pickle
import random
import tempfile
from collections import defaultdict
from typing import Any, Callable, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import torch

from mars_rec.data import dataset as D
from mars_rec.filtering import CandidateFilter, CompositeProvider, FullCatalogProvider
from mars_rec.meta_config import Column, IOType, ProjectConfig

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "negative_sampler_golden.json")
SEED = 1234

N_USERS, N_ITEMS, N_ROWS = 6, 12, 30
ITEMS = list(range(3, 3 + N_ITEMS))  # framework indices (0-2 reserved)


def _config(**overrides) -> ProjectConfig:
    config = ProjectConfig(
        base_dir="/tmp/neg-golden",
        prepare_data_frames_task=MagicMock(),
        dataset_class=MagicMock(),
        user_column=Column("user_id", IOType.INDEXABLE),
        item_column=Column("item_id", IOType.INDEXABLE),
        other_input_columns=[],
        output_column=Column("label", IOType.NUMBER),
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def _index_mapping() -> Dict[str, Dict[Any, int]]:
    return {
        "user_id": defaultdict(int, {str(u): u for u in range(3, 3 + N_USERS)}),
        "item_id": defaultdict(int, {str(10 * i): i for i in ITEMS}),
    }


def _df() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    users = rng.integers(3, 3 + N_USERS, size=N_ROWS)
    items = rng.choice(ITEMS, size=N_ROWS)
    return pd.DataFrame(
        {
            "user_id": users,
            "item_id": items,
            "label": [1.0] * N_ROWS,
            "timestamp": np.arange(N_ROWS) * 10,
            "popularity": rng.integers(1, 50, size=N_ROWS).astype(float),
            "hard_negatives": [[int(x) for x in rng.choice(ITEMS, size=3, replace=False)] for _ in range(N_ROWS)],
            "available_items": [[int(x) for x in rng.choice(ITEMS, size=6, replace=False)] for _ in range(N_ROWS)],
            "item_group": [f"g{item % 3}" for item in items],
        }
    )


def _neighbors_path(tmp: str) -> str:
    rng = np.random.default_rng(11)
    table = {str(10 * i): [str(10 * int(j)) for j in rng.choice(ITEMS, size=5, replace=False)] for i in ITEMS}
    path = os.path.join(tmp, "neighbors.pkl")
    with open(path, "wb") as f:
        pickle.dump(table, f)
    return path


class _OddItems(CandidateFilter):
    def mask(self, row, full_catalog):
        return (full_catalog % 2) == 1


def _provider_config(**overrides) -> ProjectConfig:
    return _config(
        candidate_provider_factory=lambda pc, im, extras: CompositeProvider(
            filters=[_OddItems()], min_pool=1, fallback=FullCatalogProvider()
        ),
        **overrides,
    )


class _Scorer(torch.nn.Module):
    """Deterministic, non-monotonic score so DNS picks are not just max(item)."""

    def forward(self, user_id, item_id):
        return ((item_id * 7 + user_id * 3) % 11).float()


def _dns(ds):
    ds.set_model(_Scorer(), device="cpu")
    return ds


# name -> builder(tmp_dir) -> (dataset, epochs to record (for set_epoch) or None)
CASES: Dict[str, Callable[[str], Any]] = {
    "interactions": lambda tmp: D.InteractionsDataset(_df(), None, _config(), _index_mapping()),
    "uniform": lambda tmp: D.InteractionsWithNegativeItemGenerationDataset(
        _df(), None, _config(), _index_mapping(), negative_proportion=0.5
    ),
    "uniform_0.8": lambda tmp: D.InteractionsWithNegativeItemGenerationDataset(
        _df(), None, _config(), _index_mapping(), negative_proportion=0.8
    ),
    "available_items": lambda tmp: D.InteractionsWithNegativeItemGenerationByAvailableItemsDataset(
        _df(), None, _config(available_items_column_name="available_items"), _index_mapping(), negative_proportion=0.5
    ),
    "popularity": lambda tmp: D.InteractionsWithPopularityBasedNegativeSamplingDataset(
        _df(), None, _config(), _index_mapping(), negative_proportion=0.5
    ),
    "popularity_column": lambda tmp: D.InteractionsWithPopularityBasedNegativeSamplingDataset(
        _df(), None, _config(), _index_mapping(), negative_proportion=0.5, popularity_column="popularity"
    ),
    "hard_mining": lambda tmp: D.InteractionsWithHardNegativeMiningDataset(
        _df(), None, _config(), _index_mapping(), negative_proportion=0.5, hard_negative_ratio=0.5
    ),
    "in_batch": lambda tmp: D.InteractionsWithInBatchNegativesDataset(_df(), None, _config(), _index_mapping()),
    "in_batch_random": lambda tmp: D.InteractionsWithInBatchNegativesDataset(
        _df(), None, _config(), _index_mapping(), include_random_negatives=True, random_negative_proportion=0.4
    ),
    "time_aware": lambda tmp: D.InteractionsWithTimeAwareNegativeSamplingDataset(
        _df(), None, _config(timestamp_column_name="timestamp"), _index_mapping(), negative_proportion=0.5
    ),
    "curriculum": lambda tmp: D.InteractionsWithCurriculumNegativeSamplingDataset(
        _df(), None, _config(), _index_mapping(), negative_proportion=0.5, total_epochs=6, warmup_epochs=1
    ),
    "embedding_hard": lambda tmp: D.InteractionsWithEmbeddingHardNegativeDataset(
        _df(), None, _config(), _index_mapping(), negative_proportion=0.5, neighbors_path=_neighbors_path(tmp)
    ),
    "candidate_provider": lambda tmp: D.InteractionsWithCandidateProviderNegativeDataset(
        _df(), None, _provider_config(), _index_mapping(), negative_proportion=0.5
    ),
    "dns_uniform_fallback": lambda tmp: D.InteractionsWithDynamicNegativeMiningDataset(
        _df(), None, _config(), _index_mapping(), negative_proportion=0.5, candidates_per_slot=4
    ),
    "dns": lambda tmp: _dns(
        D.InteractionsWithDynamicNegativeMiningDataset(
            _df(), None, _config(), _index_mapping(), negative_proportion=0.5, candidates_per_slot=4
        )
    ),
    "dns_warmup": lambda tmp: _dns(
        D.InteractionsWithDynamicNegativeMiningDataset(
            _df(), None, _config(), _index_mapping(), negative_proportion=0.5, candidates_per_slot=4, warmup_steps=1
        )
    ),
    "dns_candidate_provider": lambda tmp: _dns(
        D.InteractionsWithDynamicNegativeMiningCandidateProviderDataset(
            _df(), None, _provider_config(), _index_mapping(), negative_proportion=0.5, candidates_per_slot=3
        )
    ),
    "dns_candidate_provider_lazy": lambda tmp: _dns(
        D.InteractionsWithDynamicNegativeMiningCandidateProviderDataset(
            _df(),
            None,
            _provider_config(),
            _index_mapping(),
            negative_proportion=0.5,
            candidates_per_slot=3,
            precompute_eligibles=False,
        )
    ),
    "mixed_dns_uniform": lambda tmp: _dns(
        D.InteractionsWithMixedDnsUniformDataset(
            _df(), None, _config(), _index_mapping(), negative_proportion=0.5, candidates_per_slot=4
        )
    ),
    "mixed_hard": lambda tmp: D.InteractionsWithMixedHardNegativeDataset(
        _df(), None, _config(), _index_mapping(), negative_proportion=0.5, neighbors_path=_neighbors_path(tmp)
    ),
    "group_fair": lambda tmp: D.InteractionsWithGroupFairNegativeSamplingDataset(
        _df(), None, _config(), _index_mapping(), negative_proportion=0.5, group_column="item_group", beta=1.0
    ),
    "group_fair_hard": lambda tmp: _dns(
        D.InteractionsWithGroupFairNegativeSamplingDataset(
            _df(), None, _config(), _index_mapping(), negative_proportion=0.5, group_column="item_group", corpus_size=4
        )
    ),
}

#: Cases whose sampling depends on the epoch (``set_epoch``).
EPOCHS = {"curriculum": [0, 2, 5]}


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "values": value.tolist()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _seed() -> None:
    np.random.seed(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)


def record(ds) -> List[Any]:
    """Batches under a fixed seed: the whole epoch, mixed indices, negatives only, one int."""
    _seed()
    n = len(ds)
    out = [ds[list(range(n))]]
    positives = min(n, N_ROWS)
    if n > positives:
        out.append(ds[[0, positives, 1, positives + 1, n - 1]])
        out.append(ds[list(range(positives, n))])
    out.append(ds[n - 1])
    return [_plain(batch) for batch in out]


def record_case(name: str, tmp: str) -> Any:
    ds = CASES[name](tmp)
    if name in EPOCHS:
        result = {}
        for epoch in EPOCHS[name]:
            ds.set_epoch(epoch)
            result[str(epoch)] = record(ds)
        return result
    return record(ds)


def record_all() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        return {name: record_case(name, tmp) for name in CASES}


if __name__ == "__main__":
    golden = record_all()
    with open(GOLDEN_PATH, "w") as f:
        json.dump(golden, f)
    print(f"wrote {GOLDEN_PATH} ({len(golden)} cases)")
