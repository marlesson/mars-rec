"""Export a trained model for serving without the framework.

:func:`export_model` loads a run (``params.json`` + ``model/weights.ckpt`` +
``model/index_mapping.pkl``), exports the recommender's ``forward`` with a
dynamic batch dimension, reloads the exported file and checks it against the
original model on two batch sizes. It writes the file and an
``export.json`` manifest (the serving contract) to ``model/export/``.

Formats:

- ``pt2`` (default): :func:`torch.export.export`, saved with
  :func:`torch.export.save`; load with ``torch.export.load(path).module()``.
  The format PyTorch recommends, with no extra dependency.
- ``torchscript``: :func:`torch.jit.trace`; load with :func:`torch.jit.load`. Not
  available from torch 2.16 (TorchScript removed): the export fails with a clear error.
  For runtimes that still need TorchScript (PyTorch deprecates ``torch.jit``).
  Tracing records one execution path, so data-dependent control flow is frozen.
- ``onnx``: :func:`torch.onnx.export`. Needs the ``onnx`` and ``onnxscript``
  packages, which MARS-Rec does not install; checked with ``onnxruntime`` when
  it is installed.

The exported graph takes the **indexed** inputs ``forward`` receives, in
``ProjectConfig.input_columns`` order, and returns what ``forward`` returns.
Mapping raw ids to indices (``index_mapping.pkl``) and any pre-processing
stay outside the export; ``export.json`` lists every input with its column
type, dtype and shape.

Example inputs are real rows of the run's validation split by default (see
:func:`example_inputs`), so array, sequence and item-metadata inputs have
their real shapes.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from mars_rec.meta_config import IOType, ProjectConfig
from mars_rec.utils.files import get_model_dir

logger = logging.getLogger(__name__)

FORMATS = ("pt2", "torchscript", "onnx")
_FILE_NAMES = {"pt2": "model.pt2", "torchscript": "model.torchscript.pt", "onnx": "model.onnx"}
_SCALAR_TYPES = (IOType.INDEXABLE, IOType.NUMBER)
EXPORT_DIR_NAME = "export"


class ExportError(RuntimeError):
    """The model cannot be exported, or the exported file does not reproduce it."""


def get_export_dir(task_dir: str) -> str:
    """Default output directory of :func:`export_model` (``model/export/``)."""
    return os.path.join(get_model_dir(task_dir), EXPORT_DIR_NAME)


# ---------------------------------------------------------------------------
# Example inputs
# ---------------------------------------------------------------------------


def _as_tensors(values: Sequence[Any], device: str) -> List[torch.Tensor]:
    return [torch.as_tensor(v).to(device) for v in values]


def _batch_from(dataset, batch_size: int, device: str) -> List[torch.Tensor]:
    from torch.utils.data._utils.collate import default_convert

    n = min(batch_size, len(dataset))
    if n < 2:
        raise ExportError("need at least 2 example rows to export a dynamic batch dimension")
    inputs, _ = default_convert(dataset[list(range(n))])
    return _as_tensors(inputs if isinstance(inputs, (list, tuple)) else [inputs], device)


def _split_dataset(task_dir: str):
    """Validation (else test) dataset of the run, built exactly as training builds it."""
    from mars_rec.simulation.training import SupervisedModelTraining, load_torch_model_training_from_task_dir

    task = load_torch_model_training_from_task_dir(SupervisedModelTraining, task_dir)
    task._source_task_dir = task_dir  # reuse this run's index_mapping.pkl, wherever the run lives
    dataset = task.val_dataset
    return dataset if len(dataset) >= 2 else task.test_dataset


def example_inputs(
    task_dir: str,
    project_config: ProjectConfig,
    index_mapping: Dict[str, Dict[Any, int]],
    data_path: Optional[str] = None,
    batch_size: int = 8,
    device: str = "cpu",
) -> Tuple[List[torch.Tensor], str]:
    """A batch of ``forward`` inputs to export with, and where it came from.

    1. ``data_path``: raw rows (``.parquet`` / ``.csv``) pre-processed like
       ``mars-rec predict``. Not for projects with ``metadata_columns``: those
       inputs come from the item metadata table, not from the rows.
    2. Otherwise the run's validation split (test split if it is too small),
       built by the training dataset class: real lengths for array and
       sequence inputs, and the metadata inputs. Needs the run's dataset files.
    3. If they are missing and every input is a scalar: a synthetic batch.

    :raises ExportError: no usable source, or fewer than 2 rows.
    """
    if data_path is not None:
        if project_config.metadata_columns:
            raise ExportError(
                "This project has metadata_columns, which come from the item metadata table and not from "
                "--data rows. Omit --data to export with rows of the run's validation split."
            )
        import pandas as pd

        from mars_rec.inference import preprocess_raw_data

        raw = pd.read_parquet(data_path) if data_path.endswith(".parquet") else pd.read_csv(data_path)
        _, dataset = preprocess_raw_data(raw.head(batch_size), project_config, index_mapping)
        return _batch_from(dataset, batch_size, device), f"--data {data_path}"

    try:
        return _batch_from(_split_dataset(task_dir), batch_size, device), "validation split of the run"
    except (OSError, ValueError, KeyError) as e:
        reason = f"{type(e).__name__}: {e}"

    non_scalar = [c.name for c in project_config.input_columns if c.type not in _SCALAR_TYPES]
    if non_scalar or project_config.metadata_columns:
        raise ExportError(
            f"Cannot read the run's dataset ({reason}), and input column(s) "
            f"{non_scalar or [c.name for c in project_config.metadata_columns]} need real values: run the "
            "export where the run's dataset is (same OUTPUT_PATH), or pass raw rows with --data."
        )
    logger.warning("Run dataset unavailable (%s): exporting with a synthetic batch", reason)
    batch = [
        torch.full(
            (max(2, batch_size),),
            3 if c.type == IOType.INDEXABLE else 0,  # 3 = first real index (0-2 are reserved)
            dtype=torch.long if c.type == IOType.INDEXABLE else torch.float32,
            device=device,
        )
        for c in project_config.input_columns
    ]
    return batch, "synthetic (scalar inputs only)"


# ---------------------------------------------------------------------------
# Export + check
# ---------------------------------------------------------------------------


def _first_tensor(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (list, tuple)) and output and torch.is_tensor(output[0]):
        return output[0]
    raise ExportError(f"forward() returned {type(output).__name__}; only tensor outputs can be exported")


def _dynamic_shapes(model: nn.Module, n_inputs: int) -> Dict[str, Any]:
    """Dynamic batch dimension for every input, shaped like ``forward``'s signature.

    ``torch.export`` matches ``dynamic_shapes`` against the parameters, so a
    ``forward(self, *features)`` needs ``{"features": (spec, spec, ...)}``.
    """
    batch = torch.export.Dim("batch")
    shapes: Dict[str, Any] = {}
    i = 0
    for p in inspect.signature(model.forward).parameters.values():
        if i >= n_inputs:
            break
        if p.kind is p.VAR_POSITIONAL:
            shapes[p.name] = tuple({0: batch} for _ in range(n_inputs - i))
            i = n_inputs
        elif p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            shapes[p.name] = {0: batch}
            i += 1
    return shapes


def torchscript_available() -> bool:
    """Whether this torch still ships TorchScript tracing (removed in torch 2.16)."""
    return hasattr(torch.jit, "trace")


def _export(model: nn.Module, inputs: Tuple[torch.Tensor, ...], fmt: str, path: str, names: List[str]) -> None:
    if fmt == "pt2":
        program = torch.export.export(model, inputs, dynamic_shapes=_dynamic_shapes(model, len(inputs)))
        torch.export.save(program, path)
    elif fmt == "torchscript":
        if not torchscript_available():
            raise ExportError(
                f"torch {torch.__version__} no longer ships TorchScript (torch.jit.trace): "
                "use --format pt2 (torch.export) or onnx"
            )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*torch.jit.*deprecated.*")
            traced = torch.jit.trace(model, inputs, check_trace=False)
        torch.jit.save(traced, path)
    elif fmt == "onnx":
        try:
            import onnx  # noqa: F401
            import onnxscript  # noqa: F401
        except ImportError as e:
            raise ExportError("ONNX export needs the onnx and onnxscript packages: pip install onnx onnxscript") from e
        torch.onnx.export(
            model,
            inputs,
            path,
            input_names=names,
            output_names=["output"],
            dynamic_shapes=_dynamic_shapes(model, len(inputs)),
            dynamo=True,
        )
    else:
        raise ExportError(f"Unknown format {fmt!r}; use one of {', '.join(FORMATS)}")


def _load_and_run(fmt: str, path: str, inputs: Sequence[torch.Tensor]) -> Optional[torch.Tensor]:
    """Run the exported file on ``inputs``; ``None`` when it cannot be run here (ONNX without onnxruntime)."""
    if fmt == "pt2":
        return _first_tensor(torch.export.load(path).module()(*inputs))
    if fmt == "torchscript":
        return _first_tensor(torch.jit.load(path)(*inputs))
    try:
        import onnxruntime
    except ImportError:
        return None
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    feeds = {i.name: t.cpu().numpy() for i, t in zip(session.get_inputs(), inputs)}
    return torch.as_tensor(session.run(None, feeds)[0])


def _check(model, fmt, path, inputs, atol) -> Dict[str, Any]:
    """Exported vs. original output on the example batch and on a smaller one (dynamic batch)."""
    report: Dict[str, Any] = {"checked": False}
    for label, batch in (("example", inputs), ("smaller", tuple(t[:-1] for t in inputs))):
        with torch.no_grad():
            expected = _first_tensor(model(*batch)).detach().cpu()
            got = _load_and_run(fmt, path, batch)
        if got is None:
            report["reason"] = "onnxruntime is not installed"
            return report
        got = got.detach().cpu()
        if got.shape != expected.shape:
            raise ExportError(f"{fmt}: output shape {tuple(got.shape)} != {tuple(expected.shape)} on the {label} batch")
        diff = float((got.float() - expected.float()).abs().max()) if expected.numel() else 0.0
        if diff > atol:
            raise ExportError(f"{fmt}: outputs differ from the model by {diff:.3g} (> {atol}) on the {label} batch")
        report[f"max_abs_diff_{label}"] = diff
    report["checked"] = True
    return report


def _shape(t: torch.Tensor) -> List[Any]:
    return ["batch", *t.shape[1:]]


def export_model(
    task_dir: str,
    fmt: str = "pt2",
    output_dir: Optional[str] = None,
    data_path: Optional[str] = None,
    batch_size: int = 8,
    device: str = "cpu",
    atol: float = 1e-4,
) -> Dict[str, Any]:
    """Export the model of a run and write it with an ``export.json`` manifest.

    :param task_dir: Task directory of the trained run.
    :param fmt: ``pt2`` (default), ``torchscript`` or ``onnx``.
    :param output_dir: Where to write; defaults to ``model/export/`` in the run.
    :param data_path: Raw example rows, needed for array / sequence inputs.
    :param batch_size: Example rows to export and check with.
    :param device: Device the model is loaded and exported on.
    :param atol: Largest accepted difference between exported and original outputs.
    :returns: The manifest that was written.
    :raises ExportError: the export failed or does not reproduce the model.
    """
    from mars_rec.inference import load_trained_model

    if fmt not in FORMATS:
        raise ExportError(f"Unknown format {fmt!r}; use one of {', '.join(FORMATS)}")
    model, project_config, index_mapping, params = load_trained_model(task_dir, device)
    model.eval()
    example, source = example_inputs(task_dir, project_config, index_mapping, data_path, max(2, batch_size), device)
    inputs = tuple(example)
    names = [c.name for c in project_config.input_columns]
    if len(names) != len(inputs):  # e.g. metadata embeddings appended by the dataset
        names = [f"input_{i}" for i in range(len(inputs))]
    with torch.no_grad():
        output = _first_tensor(model(*inputs))

    output_dir = output_dir or get_export_dir(task_dir)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, _FILE_NAMES[fmt])
    try:
        with torch.no_grad():
            _export(model, inputs, fmt, path, names)
    except ExportError:
        raise
    except Exception as e:  # noqa: BLE001 — exporter errors are many and version-specific
        raise ExportError(f"{fmt} export of {type(model).__name__} failed: {type(e).__name__}: {e}") from e
    check = _check(model, fmt, path, inputs, atol)

    column_types = {c.name: c.type.name for c in project_config.input_columns}
    manifest = {
        "format": fmt,
        "file": os.path.basename(path),
        "torch_version": torch.__version__,
        "task_id": os.path.basename(os.path.normpath(task_dir)),
        "recommender_module_class": params.get("recommender_module_class"),
        "loss_function": params.get("loss_function"),
        "inputs": [
            {
                "name": n,
                "column_type": column_types.get(n),
                "dtype": str(t.dtype).replace("torch.", ""),
                "shape": _shape(t),
            }
            for n, t in zip(names, inputs)
        ],
        "output": {"dtype": str(output.dtype).replace("torch.", ""), "shape": _shape(output)},
        "example_inputs": source,
        "preprocessing": (
            "Inputs are indices, not raw ids: map raw values with the run's model/index_mapping.pkl "
            "(0 = unknown) exactly as training does."
        ),
        "check": check,
    }
    with open(os.path.join(output_dir, "export.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Exported %s → %s (check: %s)", fmt, path, "passed" if check["checked"] else check.get("reason"))
    return manifest
