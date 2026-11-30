"""Tests for ``mars_rec.utils.serialization`` — loading task artifacts without running their code."""

from __future__ import annotations

import os
import pickle
from collections import OrderedDict, defaultdict

import numpy as np
import pytest
import torch

from mars_rec.utils.index_mapping import create_index_mapping
from mars_rec.utils.serialization import (
    TRUST_ARTIFACTS_ENV,
    UnsafeArtifactError,
    load_checkpoint_state_dict,
    load_index_mapping,
    recommender_state_dict,
)


class _Payload:
    """Unpickling this creates ``marker``: proof that the file ran code."""

    def __init__(self, marker: str) -> None:
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


class _Custom:
    """A harmless class that is simply not on the allow-list."""

    def __init__(self, value: int = 1) -> None:
        self.value = value

    def __eq__(self, other) -> bool:
        return isinstance(other, _Custom) and other.value == self.value

    def __hash__(self) -> int:
        return hash(self.value)


@pytest.fixture
def untrusted(monkeypatch):
    monkeypatch.delenv(TRUST_ARTIFACTS_ENV, raising=False)


@pytest.fixture
def trusted(monkeypatch):
    monkeypatch.setenv(TRUST_ARTIFACTS_ENV, "1")


def _dump(path, obj) -> str:
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return str(path)


# ---------------------------------------------------------------------------
# Index mapping
# ---------------------------------------------------------------------------


class TestLoadIndexMapping:
    def test_round_trips_a_real_mapping(self, tmp_path, untrusted):
        """What ``create_index_mapping`` builds: defaultdict, numpy scalar keys, str keys."""
        mapping = {
            "user_id": create_index_mapping(np.array([10, 20, 30, 10], dtype=np.int64)),
            "item_id": create_index_mapping(np.array(["a", "b", None], dtype=object)),
            "tags": defaultdict(int, {np.str_("x"): 3, 1.5: 4, (1, 2): 5}),
            "ordered": OrderedDict(a=3),
            "array": np.arange(3),
        }
        loaded = load_index_mapping(_dump(tmp_path / "index_mapping.pkl", mapping))

        # repr keeps the key / value types (np.int64, np.str_) and, unlike ==,
        # treats the NaN key create_index_mapping adds as equal to itself.
        assert repr(loaded) == repr(mapping)
        assert isinstance(loaded["user_id"], defaultdict)
        assert loaded["user_id"]["never-seen"] == 0  # default_factory survives
        np.testing.assert_array_equal(loaded["array"], mapping["array"])

    def test_refuses_code_execution(self, tmp_path, untrusted):
        marker = tmp_path / "pwned"
        path = _dump(tmp_path / "index_mapping.pkl", {"user_id": _Payload(str(marker))})

        with pytest.raises(UnsafeArtifactError, match=TRUST_ARTIFACTS_ENV):
            load_index_mapping(path)
        assert not marker.exists()

    def test_refuses_unknown_class(self, tmp_path, untrusted):
        path = _dump(tmp_path / "index_mapping.pkl", {"user_id": {_Custom(): 3}})
        with pytest.raises(UnsafeArtifactError, match="_Custom"):
            load_index_mapping(path)

    def test_trust_env_loads_unknown_class(self, tmp_path, trusted, caplog):
        path = _dump(tmp_path / "index_mapping.pkl", {"user_id": {_Custom(7): 3}})
        assert load_index_mapping(path) == {"user_id": {_Custom(7): 3}}
        assert TRUST_ARTIFACTS_ENV in caplog.text


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


class TestRecommenderStateDict:
    def test_strips_only_the_leading_prefix(self):
        """``str.replace`` used to turn ``submodule.weight`` into ``subweight``."""
        state = {"module.encoder.submodule.weight": 1, "module.bias": 2}
        assert recommender_state_dict(state) == {"encoder.submodule.weight": 1, "bias": 2}

    def test_drops_non_recommender_keys(self):
        """``loss_fn.pos_weight`` (BCEWithLogitsLoss) is not part of the model."""
        state = {"module.bias": 2, "loss_fn.pos_weight": 3}
        assert recommender_state_dict(state) == {"bias": 2}

    def test_plain_state_dict_is_unchanged(self):
        assert recommender_state_dict({"bias": 2}) == {"bias": 2}


class TestLoadCheckpointStateDict:
    def _lightning_checkpoint(self, **extra):
        return {
            "epoch": 3,
            "state_dict": OrderedDict(
                {"module.linear.weight": torch.ones(2), "loss_fn.pos_weight": torch.tensor([2.0])}
            ),
            "optimizer_states": [{"state": {}, "param_groups": [{"lr": 1e-3, "betas": (0.9, 0.999)}]}],
            "callbacks": {"EarlyStopping": {"best_score": torch.tensor(0.4), "patience": 3}},
            **extra,
        }

    def test_loads_lightning_checkpoint(self, tmp_path, untrusted):
        path = tmp_path / "weights.ckpt"
        torch.save(self._lightning_checkpoint(), path)

        state = load_checkpoint_state_dict(str(path))
        assert list(state) == ["linear.weight"]
        assert torch.equal(state["linear.weight"], torch.ones(2))

    def test_loads_bare_state_dict(self, tmp_path, untrusted):
        path = tmp_path / "weights.ckpt"
        torch.save({"linear.weight": torch.zeros(2)}, path)
        assert list(load_checkpoint_state_dict(str(path))) == ["linear.weight"]

    def test_refuses_code_execution(self, tmp_path, untrusted):
        marker = tmp_path / "pwned"
        path = tmp_path / "weights.ckpt"
        torch.save(self._lightning_checkpoint(hyper_parameters=_Payload(str(marker))), path)
        assert not marker.exists()  # saving only records the call; loading would run it

        with pytest.raises(UnsafeArtifactError, match=TRUST_ARTIFACTS_ENV):
            load_checkpoint_state_dict(str(path))
        assert not marker.exists()

    def test_trust_env_loads_custom_objects(self, tmp_path, trusted):
        path = tmp_path / "weights.ckpt"
        torch.save(self._lightning_checkpoint(hyper_parameters=_Custom()), path)
        assert list(load_checkpoint_state_dict(str(path))) == ["linear.weight"]

    def test_rejects_file_without_state_dict(self, tmp_path, untrusted):
        path = tmp_path / "weights.ckpt"
        torch.save([torch.ones(1)], path)
        with pytest.raises(ValueError, match="no state_dict"):
            load_checkpoint_state_dict(str(path))
