"""Split strategies of ``BasePrepareDataFrames`` (issue #68)."""

from __future__ import annotations

import json

import luigi
import numpy as np
import pandas as pd
import pytest

from mars_rec.data.task import BasePrepareDataFrames


class _Prep(BasePrepareDataFrames):
    dataset_dir_param: str = luigi.Parameter(default="/tmp/unused")
    use_timestamp: bool = luigi.BoolParameter(default=True)

    @property
    def dataset_dir(self):
        return self.dataset_dir_param

    @property
    def read_data_frame_path(self):
        return None

    @property
    def timestamp_property(self):
        return "ts" if self.use_timestamp else None


def _prep(**params) -> _Prep:
    luigi.task_register.Register.clear_instance_cache()
    params.setdefault("available_items_column_name", "")
    return _Prep(**params)


def _frame() -> pd.DataFrame:
    # u0: 6 rows, u1: 4 rows, u2: 1 row. ts has a tie inside u0 (rows 2 and 3).
    return pd.DataFrame(
        {
            "user_id": ["u0", "u1", "u0", "u0", "u1", "u0", "u2", "u1", "u0", "u1", "u0"],
            "item_id": [f"i{i}" for i in range(11)],
            "ts": [5, 1, 7, 7, 3, 2, 4, 9, 1, 6, 9],
            "split": ["train", "train", "val", "test", "train", "train", "valid", "test", "train", "train", "test"],
        }
    )


def _items(part: pd.DataFrame):
    return sorted(part["item_id"])


def _check_disjoint(train, val, test, df):
    ids = _items(train) + _items(val) + _items(test)
    assert sorted(ids) == sorted(df["item_id"]) and len(set(ids)) == len(ids)


# ---------------------------------------------------------------------------
# column
# ---------------------------------------------------------------------------


class TestColumn:
    def test_routes_rows_and_lists_unknown_values(self):
        df = _frame()
        with pytest.raises(ValueError, match=r"observed values \['test', 'train', 'val', 'valid'\]"):
            _prep(split_strategy="column").split_dataset(df)
        train, val, test = _prep(split_strategy="column", split_values={"val": ["val", "valid"]}).split_dataset(df)
        assert _items(val) == ["i2", "i6"]
        assert _items(test) == ["i10", "i3", "i7"]
        _check_disjoint(train, val, test, df)

    def test_custom_column_and_bad_keys(self):
        df = _frame().rename(columns={"split": "fold"})
        df["fold"] = df["fold"].replace({"valid": "val"})
        train, val, test = _prep(split_strategy="column", split_column="fold").split_dataset(df)
        assert len(train) == 6 and len(val) == 2 and len(test) == 3
        with pytest.raises(ValueError, match="split column"):
            _prep(split_strategy="column").split_dataset(df)
        with pytest.raises(ValueError, match="train / val / test"):
            _prep(split_strategy="column", split_column="fold", split_values={"dev": "val"}).split_dataset(df)


# ---------------------------------------------------------------------------
# per_user_ratio
# ---------------------------------------------------------------------------


class TestPerUserRatio:
    def test_cuts_each_user_by_ratio(self):
        df = _frame()
        prep = _prep(split_strategy="per_user_ratio", user_column="user_id", test_size=0.34, val_size=0.34)
        train, val, test = prep.split_dataset(df)
        _check_disjoint(train, val, test, df)
        counts = {
            name: part["user_id"].value_counts().to_dict() for name, part in [("tr", train), ("va", val), ("te", test)]
        }
        # u0: 6 rows → round(2.04)=2 test, 2 val, 2 train; u1: 4 rows → 1 / 1 / 2; u2 (1 row < 3) → train.
        assert counts["te"] == {"u0": 2, "u1": 1}
        assert counts["va"] == {"u0": 2, "u1": 1}
        assert counts["tr"] == {"u0": 2, "u1": 2, "u2": 1}

    def test_deterministic_with_split_seed(self):
        df = _frame()

        def run(split_seed, seed=42):
            parts = _prep(
                split_strategy="per_user_ratio",
                user_column="user_id",
                test_size=0.3,
                val_size=0.3,
                split_seed=split_seed,
                seed=seed,
            ).split_dataset(df)
            return [_items(p) for p in parts]

        assert run(7) == run(7)
        assert any(run(s) != run(7) for s in range(8, 20))
        assert run(-1, seed=7) == run(7, seed=99)  # split_seed wins; -1 falls back to seed

    def test_always_keeps_a_training_row(self):
        df = _frame()
        train, val, test = _prep(
            split_strategy="per_user_ratio", user_column="user_id", test_size=0.9, val_size=0.9, min_user_interactions=1
        ).split_dataset(df)
        assert set(train["user_id"]) == {"u0", "u1", "u2"}

    def test_needs_the_user_column(self):
        with pytest.raises(ValueError, match="user column"):
            _prep(split_strategy="per_user_ratio").split_dataset(_frame())


# ---------------------------------------------------------------------------
# per_user_time
# ---------------------------------------------------------------------------


class TestPerUserTime:
    def test_leave_last_out(self):
        df = _frame()
        train, val, test = _prep(split_strategy="per_user_time", user_column="user_id").split_dataset(df)
        _check_disjoint(train, val, test, df)
        # u0 by ts: i8(1) i5(2) i0(5) i2(7) i3(7) i10(9): tie i2/i3 kept in frame order → val = i3.
        # u1 by ts: i1(1) i4(3) i9(6) i7(9). u2 has one row → train.
        assert _items(test) == ["i10", "i7"]
        assert _items(val) == ["i3", "i9"]
        assert "i6" in _items(train)

    def test_several_rows_and_short_users(self):
        df = _frame()
        train, val, test = _prep(
            split_strategy="per_user_time", user_column="user_id", n_test_per_user=2, n_val_per_user=2
        ).split_dataset(df)
        # u1 has 4 rows < 2 + 2 + 1: stays in train.
        assert set(test["user_id"]) == {"u0"} and _items(test) == ["i10", "i3"]
        assert _items(val) == ["i0", "i2"]
        assert set(train[train.user_id == "u1"]["item_id"]) == {"i1", "i4", "i7", "i9"}

    def test_needs_a_timestamp(self):
        with pytest.raises(ValueError, match="timestamp_property"):
            _prep(split_strategy="per_user_time", user_column="user_id", use_timestamp=False).split_dataset(_frame())


# ---------------------------------------------------------------------------
# date
# ---------------------------------------------------------------------------


class TestDate:
    def test_numeric_boundaries(self):
        df = _frame()
        train, val, test = _prep(split_strategy="date", val_start="5", test_start="7").split_dataset(df)
        assert sorted(train["ts"]) == [1, 1, 2, 3, 4]
        assert sorted(val["ts"]) == [5, 6]
        assert sorted(test["ts"]) == [7, 7, 9, 9]

    def test_iso_dates_on_datetime_and_epoch_columns(self):
        df = _frame()
        df["ts"] = pd.to_datetime("2024-01-01") + pd.to_timedelta(df["ts"], unit="D")
        train, val, test = _prep(split_strategy="date", val_start="2024-01-06", test_start="2024-01-08").split_dataset(
            df
        )
        assert (len(train), len(val), len(test)) == (5, 2, 4)
        df["ts"] = (df["ts"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)  # Unix seconds, any resolution
        again = _prep(split_strategy="date", val_start="2024-01-06", test_start="2024-01-08").split_dataset(df)
        assert [len(p) for p in again] == [5, 2, 4]

    def test_without_validation_and_errors(self):
        df = _frame()
        train, val, test = _prep(split_strategy="date", test_start="7").split_dataset(df)
        assert len(val) == 0 and len(test) == 4
        with pytest.raises(ValueError, match="test_start"):
            _prep(split_strategy="date").split_dataset(df)
        with pytest.raises(ValueError, match="must not be after"):
            _prep(split_strategy="date", val_start="8", test_start="7").split_dataset(df)


# ---------------------------------------------------------------------------
# Task ids and the training task
# ---------------------------------------------------------------------------


def test_data_task_id_unchanged_at_defaults():
    plain = _prep()
    assert "split_strategy" not in plain.to_str_params(only_significant=True)
    assert _prep(split_strategy="global").task_id == plain.task_id
    assert _prep(split_strategy="date", test_start="5").task_id != plain.task_id


def test_balance_still_applies_after_the_split():
    df = _frame()
    df["label"] = [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    train, _, _ = _prep(
        split_strategy="column",
        split_values={"val": ["val", "valid"]},
        sampling_strategy="oversample",
        balance_fields=["label"],
    ).split_dataset(df)
    assert train["label"].value_counts().nunique() == 1


@pytest.fixture
def env(tmp_path, monkeypatch):
    luigi.task_register.Register.clear_instance_cache()
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_training_forwards_only_the_strategy_it_uses(env):
    from mars_rec.simulation.training import SupervisedModelTraining

    base = dict(
        project="examples.synthetic.config.synthetic",
        recommender_module_class="examples.synthetic.model.SyntheticMF",
        recommender_extra_params={"n_factors": 8},
        epochs=1,
        batch_size=256,
        loss_function="bce_logits",
        negative_proportion=0.5,
        test_size=0.1,
        val_size=0.1,
        metrics=["loss"],
        device="cpu",
        ranking_metrics=True,
        sample_size_eval=50,
        generator_workers=0,
    )
    plain = SupervisedModelTraining(**base)
    assert "split_strategy" not in plain.prepare_data_frames.to_str_params(only_significant=True)
    task = SupervisedModelTraining(**base, split_strategy="per_user_time", n_test_per_user=2)
    assert task.task_id != plain.task_id
    prep = task.prepare_data_frames
    assert (prep.split_strategy, prep.n_test_per_user, prep.user_column) == ("per_user_time", 2, "user_id")

    luigi.build([task], local_scheduler=True, log_level="ERROR")
    test = pd.read_csv(prep.output()[2].path)
    assert test.groupby("user_id").size().max() == 2  # the last two events of each user
    from mars_rec.utils.files import get_metadata_path

    with open(get_metadata_path(task.task_dir)) as f:
        split = json.load(f)["ranking_protocol"]["split"]
    assert split == {"strategy": "per_user_time", "n_test_per_user": 2, "n_val_per_user": 1, "min_user_interactions": 3}
