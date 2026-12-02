"""Fail-fast checks of the contract between a project, its model and the loss.

The most common training failures are a ``forward()`` that does not match
``ProjectConfig.input_columns`` and an output shape that does not match the
loss. Left alone they surface deep inside Lightning, after the data has
been loaded and indexed, as ``TypeError: forward() takes 3 positional
arguments but 4 were given`` or ``target size != input size``. Some never
fail at all: ``mse`` broadcasts a ``[B, 1]`` output against a ``[B]``
target into a ``[B, B]`` loss and trains on the wrong objective.

:func:`validate_model_contract` runs before training, on one small real
batch, and raises :class:`ModelContractError` with the project's column
names, the batch shapes and the expected output shape:

1. :func:`check_forward_signature` — ``forward()`` accepts as many
   positional inputs as the dataset yields.
2. A forward pass on the batch.
3. :func:`check_output_shape` — the output shape matches the loss
   (see :data:`POINTWISE_LOSSES` and :data:`CLASS_LOGIT_LOSSES`).
4. A dry run of the training step (loss, auxiliary loss, metrics).

The checks run in ``eval()`` mode under ``torch.no_grad()`` and restore
every random generator they touch, so the training that follows is
identical to a run without them.
"""

from __future__ import annotations

import contextlib
import inspect
import random
import warnings
from typing import Any, Iterator, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

#: Losses comparing one score per row with a ``[B]`` target: the output must be exactly ``[B]``.
POINTWISE_LOSSES = frozenset({"bce", "bce_logits", "bce_logits_smooth", "mse", "implicit_feedback_bce"})

#: Losses reading ``[B, C]`` logits against ``[B]`` class indices.
CLASS_LOGIT_LOSSES = frozenset({"ce", "nll"})


class ModelContractError(ValueError):
    """The model, the project's columns and the loss do not fit together."""


def _describe(value: Any) -> str:
    if torch.is_tensor(value):
        return f"{tuple(value.shape)} {str(value.dtype).replace('torch.', '')}"
    if isinstance(value, np.ndarray):
        return f"{value.shape} {value.dtype}"
    return type(value).__name__


def _input_lines(inputs: Sequence[Any], input_names: Sequence[str]) -> str:
    names = list(input_names) if len(input_names) == len(inputs) else [f"input_{i}" for i in range(len(inputs))]
    return "\n".join(f"  {i}. {name}: {_describe(value)}" for i, (name, value) in enumerate(zip(names, inputs)))


def check_forward_signature(module: nn.Module, n_inputs: int, input_names: Sequence[str] = ()) -> None:
    """Check that ``module.forward`` accepts ``n_inputs`` positional arguments.

    :param module: The recommender.
    :param n_inputs: Inputs the dataset yields per batch.
    :param input_names: Their column names, in order (for the message).
    :raises ModelContractError: when ``forward()`` takes too many or too few.
    """
    try:
        params = list(inspect.signature(module.forward).parameters.values())
    except (TypeError, ValueError):  # builtins / C extensions: nothing to check
        return
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        return
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    required = [p for p in positional if p.default is p.empty]
    if len(required) <= n_inputs <= len(positional):
        return
    names = ", ".join(input_names) if len(input_names) == n_inputs else f"{n_inputs} inputs"
    accepted = str(len(positional)) if len(required) == len(positional) else f"{len(required)} to {len(positional)}"
    raise ModelContractError(
        f"{type(module).__name__}.forward({', '.join(p.name for p in positional)}) accepts {accepted} "
        f"positional input(s), but the dataset yields {n_inputs}: {names}.\n"
        "forward() receives ProjectConfig.input_columns in order: user_column (if user_is_input), "
        "item_column (if item_is_input), other_input_columns, then metadata_columns. "
        "Match the signature to that list, or accept *features."
    )


def check_output_shape(output: Any, target: torch.Tensor, loss_function: str) -> None:
    """Check the model output against what ``loss_function`` expects.

    - :data:`POINTWISE_LOSSES`: exactly the target's shape, ``[B]``.
    - :data:`CLASS_LOGIT_LOSSES`: ``[B, C]`` with ``C`` above every target index.
    - ``focal_loss``: ``[B]`` logits or ``[B, C]`` probabilities.
    - Any other loss (ranking, embedding, custom) is left to the dry run.

    :raises ModelContractError: on a mismatch.
    """
    if not torch.is_tensor(output):
        if loss_function in POINTWISE_LOSSES | CLASS_LOGIT_LOSSES | {"focal_loss"}:
            raise ModelContractError(
                f"forward() returned {type(output).__name__}; loss '{loss_function}' needs a tensor."
            )
        return
    batch = target.shape[0] if target.dim() else 1
    shape = tuple(output.shape)

    if loss_function in POINTWISE_LOSSES or (loss_function == "focal_loss" and output.dim() != 2):
        if shape != tuple(target.shape):
            hint = " Add .squeeze(-1) to the return value." if shape == (batch, 1) else ""
            raise ModelContractError(
                f"forward() returned shape {shape}, but loss '{loss_function}' needs one score per row: "
                f"{tuple(target.shape)}, the target's shape.{hint}"
            )
    elif loss_function in CLASS_LOGIT_LOSSES:
        if output.dim() != 2 or shape[0] != batch:
            raise ModelContractError(
                f"forward() returned shape {shape}, but loss '{loss_function}' needs [batch_size, n_classes] "
                f"logits: ({batch}, n_classes)."
            )
        if target.numel() and int(target.max()) >= shape[1]:
            raise ModelContractError(
                f"forward() returned {shape[1]} logits per row, but the batch has target index "
                f"{int(target.max())}. Size the output layer from the output column's index mapping "
                "(max index + 1)."
            )
    elif loss_function == "focal_loss" and shape[0] != batch:
        raise ModelContractError(f"forward() returned shape {shape} for a batch of {batch} rows.")


def check_validation_loss(module: nn.Module, loss_function: str, monitors: Mapping[str, str]) -> None:
    """Refuse to select epochs by a ``val_loss`` that a ``dummy``-loss model does not have.

    With ``loss_function="dummy"`` the model returns its own loss from
    ``forward()`` in training mode, but scores in ``eval()`` mode, so there
    is no validation loss unless the model defines ``compute_loss(inputs,
    targets)``.

    :param module: The recommender.
    :param loss_function: The ``loss_function`` training parameter.
    :param monitors: Setting name → the metric it monitors (``monitor_metric``,
        the ``reduce_on_plateau`` scheduler's ``monitor``).
    :raises ModelContractError: when one of them is ``val_loss``.
    """
    if loss_function != "dummy" or callable(getattr(module, "compute_loss", None)):
        return
    using = [f"{name}={metric!r}" for name, metric in monitors.items() if metric == "val_loss"]
    if using:
        raise ModelContractError(
            f"loss_function='dummy' and {type(module).__name__} has no compute_loss(): forward() returns scores "
            f"in eval() mode, so there is no validation loss, but {', '.join(using)} depends on it. Either:\n"
            f"  - define compute_loss(self, inputs, targets) on {type(module).__name__}: it becomes the loss for "
            f"training and validation;\n"
            f"  - select epochs by validation ranking: monitor_metric='val_ndcg@10', monitor_mode='max';\n"
            f"  - or by the training loss: monitor_metric='loss'."
        )


@contextlib.contextmanager
def preserved_random_state() -> Iterator[None]:
    """Restore the ``random``, numpy and torch (CPU) generators on exit.

    Wrap anything that draws random numbers only to inspect the model (a
    negative-sampling batch, a forward pass with dropout), so that the
    training that follows draws exactly the same numbers as without it.
    """
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


@contextlib.contextmanager
def _isolated(module: nn.Module) -> Iterator[None]:
    """eval() + no_grad + :func:`preserved_random_state`, restoring train/eval mode afterwards."""
    was_training = module.training
    try:
        with preserved_random_state(), torch.no_grad(), warnings.catch_warnings():
            # LightningModule.log() outside a Trainer only warns.
            warnings.simplefilter("ignore")
            module.eval()
            yield
    finally:
        module.train(was_training)


def check_factorized_scoring(
    module: nn.Module,
    inputs: Sequence[Any],
    item_input_index: int,
    input_names: Sequence[str] = (),
    n_items: int = 4,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> None:
    """Check ``score_matrix(encode_query(x), items)`` against ``forward()`` on rows with those items.

    Scores the batch against up to ``n_items`` of its items (each row is also
    scored against items other than its own, so an ``encode_query`` that reads
    the item column is caught) and compares with ``forward()`` (or
    ``recommendation_score``) on the same rows with the item replaced. Call it
    in ``eval()`` mode.

    :raises ModelContractError: when the shapes or the scores differ.
    """
    name = type(module).__name__
    score_fn = getattr(module, "recommendation_score", None) or module
    item_ids = inputs[item_input_index]
    items = torch.unique(item_ids.reshape(-1))[:n_items]
    try:
        scores = module.score_matrix(module.encode_query(*inputs), items)
    except Exception as e:
        raise ModelContractError(
            f"{name}.encode_query / score_matrix failed on a training batch: {type(e).__name__}: {e}\n"
            f"Inputs:\n{_input_lines(inputs, input_names)}"
        ) from e
    expected_shape = (len(item_ids), len(items))
    if not torch.is_tensor(scores) or tuple(scores.shape) != expected_shape:
        raise ModelContractError(
            f"{name}.score_matrix(encode_query(inputs), items) returned {_describe(scores)}; "
            f"expected shape {expected_shape} = [batch_size, n_items]."
        )
    for j, item in enumerate(items):
        swapped = list(inputs)
        swapped[item_input_index] = torch.full_like(item_ids, int(item))
        reference = score_fn(*swapped)
        if reference.dim() > 1:
            reference = reference.squeeze(-1)
        if not torch.allclose(scores[:, j].float(), reference.float(), rtol=rtol, atol=atol):
            diff = (scores[:, j].float() - reference.float()).abs().max().item()
            raise ModelContractError(
                f"{name}.score_matrix(encode_query(x), items) does not match forward() (max abs difference "
                f"{diff:.3g} for item {int(item)}). The factorised scores must equal forward() on the row with its "
                "item replaced, with the same sigmoid convention, and encode_query must not read the item column. "
                "Fix them, or remove encode_query / score_matrix (or set ranking_scoring='expand')."
            )


def validate_model_contract(
    lightning_module: nn.Module,
    batch: Any,
    loss_function: str,
    input_names: Sequence[str] = (),
    item_input_index: Optional[int] = None,
) -> None:
    """Check signature, forward pass, output shape and training step on one batch.

    :param lightning_module: The :class:`~mars_rec.torch.lightning_module.RecommenderLightningModule`
        (or subclass) wrapping the recommender at ``.module``.
    :param batch: ``(inputs, targets)`` as yielded by the training data loader.
    :param loss_function: The ``loss_function`` training parameter.
    :param input_names: Column names of the inputs, in order (for the messages).
    :param item_input_index: Position of the item column in the inputs. When given and the
        model implements ``encode_query`` / ``score_matrix``, :func:`check_factorized_scoring` runs.
    :raises ModelContractError: describing the first check that fails.
    """
    module: nn.Module = lightning_module.module
    inputs, targets = batch
    inputs = tuple(inputs) if isinstance(inputs, (list, tuple)) else (inputs,)
    target = targets[0] if isinstance(targets, (list, tuple)) else targets
    name = type(module).__name__
    stage = "training"

    check_forward_signature(module, len(inputs), input_names)

    with _isolated(lightning_module):
        try:
            output = module(*inputs)
        except Exception as e:
            raise ModelContractError(
                f"{name}.forward() failed on a training batch: {type(e).__name__}: {e}\n"
                f"Inputs:\n{_input_lines(inputs, input_names)}"
            ) from e

        check_output_shape(output, target, loss_function)

        try:
            loss = lightning_module._shared_step(batch, "train")
            if callable(getattr(module, "compute_loss", None)):
                stage = "validation"
                lightning_module._shared_step(batch, "val")
        except Exception as e:
            raise ModelContractError(
                f"The {stage} step failed with loss '{loss_function}': {type(e).__name__}: {e}\n"
                f"forward() returned {_describe(output)}; target is {_describe(target)}.\n"
                f"Inputs:\n{_input_lines(inputs, input_names)}"
            ) from e
    if not (torch.is_tensor(loss) and loss.numel() == 1):
        raise ModelContractError(f"Loss '{loss_function}' returned {_describe(loss)}; it must return a scalar tensor.")
    if (
        item_input_index is not None
        and callable(getattr(module, "encode_query", None))
        and callable(getattr(module, "score_matrix", None))
    ):
        with _isolated(lightning_module):
            check_factorized_scoring(module, inputs, item_input_index, input_names)
