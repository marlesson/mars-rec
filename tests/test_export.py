"""Tests for ``mars_rec.export`` / ``mars-rec export``."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil

import pytest
import torch
from click.testing import CliRunner

from mars_rec import cli as cli_mod
from mars_rec.export import ExportError, example_inputs, export_model, get_export_dir, torchscript_available
from mars_rec.inference import load_trained_model
from mars_rec.meta_config import Column, IOType, ProjectConfig
from tests._fixtures.dummy_project import DummyPrep, InteractionsDataset

HAS_ONNX = all(importlib.util.find_spec(m) for m in ("onnx", "onnxscript"))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One trained LogisticRegression run (dummy project), shared by the module."""
    import luigi

    from tests._fixtures.regression import build_training_task

    root = tmp_path_factory.mktemp("export")
    mp = pytest.MonkeyPatch()
    mp.setenv("MARS_TEST_DATASET_DIR", str(root / "ds"))
    mp.chdir(root)
    luigi.task_register.Register.clear_instance_cache()
    task = build_training_task(epochs=1)
    task.requires().run()
    task.run()
    yield task.task_dir, root / "ds"
    mp.undo()


def _rows(n):
    return torch.tensor([3 + i % 5 for i in range(n)]), torch.tensor([3 + i % 12 for i in range(n)])


def _reference(task_dir, inputs):
    model, *_ = load_trained_model(task_dir)
    with torch.no_grad():
        return model(*inputs)


needs_torchscript = pytest.mark.skipif(
    not torchscript_available(), reason="this torch no longer ships TorchScript (torch.jit.trace)"
)


@pytest.mark.parametrize("fmt", ["pt2", pytest.param("torchscript", marks=needs_torchscript)])
def test_export_reloads_and_matches_the_model(trained, tmp_path, fmt):
    task_dir, _ = trained
    manifest = export_model(task_dir, fmt=fmt, output_dir=str(tmp_path))

    assert manifest["check"]["checked"] and manifest["check"]["max_abs_diff_example"] <= 1e-6
    assert manifest["example_inputs"] == "validation split of the run"
    assert [i["name"] for i in manifest["inputs"]] == ["user_id", "item_id"]
    assert manifest["inputs"][0] == {
        "name": "user_id",
        "column_type": "INDEXABLE",
        "dtype": "int64",
        "shape": ["batch"],
    }
    assert manifest["output"] == {"dtype": "float32", "shape": ["batch"]}
    assert json.loads((tmp_path / "export.json").read_text()) == manifest

    path = str(tmp_path / manifest["file"])
    loaded = torch.export.load(path).module() if fmt == "pt2" else torch.jit.load(path)
    for n in (3, 11):  # dynamic batch: sizes never seen at export time
        inputs = _rows(n)
        assert torch.allclose(loaded(*inputs), _reference(task_dir, inputs), atol=1e-6)


def test_default_output_directory(trained):
    task_dir, _ = trained
    export_model(task_dir)
    assert os.path.exists(os.path.join(get_export_dir(task_dir), "model.pt2"))
    assert get_export_dir(task_dir).endswith(os.path.join("model", "export"))


def test_synthetic_batch_when_the_dataset_is_gone(trained, tmp_path, caplog):
    import luigi

    task_dir, dataset_dir = trained
    # A new process has no cached task instance holding the already-loaded split.
    luigi.task_register.Register.clear_instance_cache()
    moved = tmp_path / "moved"
    shutil.move(str(dataset_dir), str(moved))
    try:
        manifest = export_model(task_dir, output_dir=str(tmp_path / "out"))
    finally:
        shutil.move(str(moved), str(dataset_dir))
    assert manifest["example_inputs"] == "synthetic (scalar inputs only)"
    assert manifest["check"]["checked"]
    assert "exporting with a synthetic batch" in caplog.text


def test_unknown_format(trained):
    with pytest.raises(ExportError, match="Unknown format 'tflite'"):
        export_model(trained[0], fmt="tflite")


@pytest.mark.skipif(HAS_ONNX, reason="onnx is installed here")
def test_onnx_without_packages_says_what_to_install(trained, tmp_path):
    with pytest.raises(ExportError, match="pip install onnx onnxscript"):
        export_model(trained[0], fmt="onnx", output_dir=str(tmp_path))


@pytest.mark.skipif(not HAS_ONNX, reason="needs onnx + onnxscript")
def test_onnx_export(trained, tmp_path):
    manifest = export_model(trained[0], fmt="onnx", output_dir=str(tmp_path))
    assert (tmp_path / "model.onnx").exists()
    if importlib.util.find_spec("onnxruntime"):
        assert manifest["check"]["checked"] and manifest["check"]["max_abs_diff_example"] <= 1e-5
    else:
        assert manifest["check"] == {"checked": False, "reason": "onnxruntime is not installed"}


# ---------------------------------------------------------------------------
# example_inputs: sources the export refuses
# ---------------------------------------------------------------------------


def _config(**kwargs):
    kwargs.setdefault("other_input_columns", [])
    return ProjectConfig(
        base_dir="/tmp/export",
        prepare_data_frames_task=DummyPrep,
        dataset_class=InteractionsDataset,
        user_column=Column("user_id", IOType.INDEXABLE),
        item_column=Column("item_id", IOType.INDEXABLE),
        output_column=Column("label", IOType.NUMBER),
        **kwargs,
    )


def test_array_inputs_without_dataset_or_data_are_refused(tmp_path):
    config = _config(other_input_columns=[Column("history", IOType.INDEXABLE_ARRAY, same_index_as="item_id")])
    with pytest.raises(ExportError, match=r"\['history'\] need real values"):
        example_inputs(str(tmp_path / "no-run"), config, {})


def test_data_rows_cannot_provide_item_metadata(tmp_path):
    config = _config(metadata_columns=[Column("genre_vec", IOType.FLOAT_ARRAY)])
    with pytest.raises(ExportError, match="metadata_columns"):
        example_inputs(str(tmp_path), config, {}, data_path=str(tmp_path / "rows.csv"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_torchscript_unavailable_is_a_clear_error(trained, tmp_path, monkeypatch):
    monkeypatch.delattr(torch.jit, "trace", raising=False)
    with pytest.raises(ExportError, match="no longer ships TorchScript.*pt2"):
        export_model(trained[0], fmt="torchscript", output_dir=str(tmp_path))


@needs_torchscript
def test_cli_export(trained, tmp_path):
    result = CliRunner().invoke(
        cli_mod.cli, ["export", "--model-dir", trained[0], "--format", "torchscript", "--output", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "Exported torchscript" in result.output and "Check: passed" in result.output
    assert (tmp_path / "model.torchscript.pt").exists()


def test_cli_export_error_exits_nonzero(tmp_path):
    (tmp_path / "params.json").write_text("{}")
    result = CliRunner().invoke(cli_mod.cli, ["export", "--model-dir", str(tmp_path)])
    assert result.exit_code != 0
