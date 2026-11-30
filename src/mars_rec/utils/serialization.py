"""Safe loading of the artifacts in a task directory.

``weights.ckpt`` and ``index_mapping.pkl`` are pickles. Unpickling an
arbitrary file runs arbitrary code, so a task directory downloaded from a
bucket, a colleague or a model zoo must not be able to execute anything
when it is loaded for ``predict`` / ``evaluate`` / ``visualize``.

- :func:`load_checkpoint_state_dict` reads a Lightning checkpoint with
  ``torch.load(weights_only=True)``, which only rebuilds tensors and plain
  containers, and returns the recommender's own ``state_dict``.
- :func:`load_index_mapping` reads ``index_mapping.pkl`` with an unpickler
  that accepts only the types an index mapping is made of (builtin scalars
  and containers, ``defaultdict`` / ``OrderedDict``, numpy scalars and
  arrays). Anything else is refused before it is built.

Artifacts written by older versions or by custom code may hold other
types. Setting :data:`TRUST_ARTIFACTS_ENV` (``MARS_REC_TRUST_ARTIFACTS=1``)
falls back to a full, unrestricted unpickle, with a warning. Only do this
for files you produced yourself.
"""

from __future__ import annotations

import logging
import os
import pickle
from typing import Any, Dict, Mapping

import torch

logger = logging.getLogger(__name__)

TRUST_ARTIFACTS_ENV = "MARS_REC_TRUST_ARTIFACTS"

#: Prefix Lightning adds to the recommender's parameters (``RecommenderLightningModule.module``).
MODULE_PREFIX = "module."

_ALLOWED_GLOBALS = frozenset(
    {
        ("builtins", name)
        for name in ("int", "float", "str", "bytes", "bool", "complex", "list", "tuple", "dict", "set", "frozenset")
    }
    | {("collections", "defaultdict"), ("collections", "OrderedDict")}
    # numpy scalars (np.int64 / np.str_ keys) and arrays; ``numpy.core`` before numpy 2.
    | {
        (module, name)
        for module in ("numpy._core.multiarray", "numpy.core.multiarray")
        for name in ("scalar", "_reconstruct")
    }
    | {("numpy", "dtype"), ("numpy", "ndarray")}
)


class UnsafeArtifactError(pickle.UnpicklingError):
    """An artifact needs types that cannot be loaded without running arbitrary code."""


def trust_artifacts() -> bool:
    """Whether :data:`TRUST_ARTIFACTS_ENV` opts in to unrestricted unpickling."""
    return os.environ.get(TRUST_ARTIFACTS_ENV, "").strip().lower() in {"1", "true", "yes"}


def _refuse(path: str, reason: str) -> UnsafeArtifactError:
    return UnsafeArtifactError(
        f"Refusing to load {path}: {reason}. Unpickling it could run arbitrary code. "
        f"If you produced this file yourself, set {TRUST_ARTIFACTS_ENV}=1 to load it anyway."
    )


def _warn_trusted(path: str) -> None:
    logger.warning("%s=1: loading %s with unrestricted unpickling", TRUST_ARTIFACTS_ENV, path)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def recommender_state_dict(state_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """The recommender's tensors from a Lightning ``state_dict``.

    Keeps the ``module.``-prefixed keys with the prefix removed (only the
    leading one: a layer named ``submodule`` keeps its name) and drops the
    rest, such as the ``loss_fn.pos_weight`` buffer of ``BCEWithLogitsLoss``.
    A plain ``nn.Module`` state dict (no prefixed key) is returned unchanged.
    """
    if not any(key.startswith(MODULE_PREFIX) for key in state_dict):
        return dict(state_dict)
    return {key[len(MODULE_PREFIX) :]: value for key, value in state_dict.items() if key.startswith(MODULE_PREFIX)}


def load_checkpoint_state_dict(path: str, map_location: Any = "cpu") -> Dict[str, Any]:
    """Load a Lightning checkpoint safely and return the recommender's ``state_dict``.

    :param path: ``weights.ckpt`` (or any ``torch.save`` file holding a
        ``state_dict`` key, or a bare state dict).
    :param map_location: Passed to :func:`torch.load`.
    :raises UnsafeArtifactError: when the file holds types that
        ``weights_only=True`` refuses and :data:`TRUST_ARTIFACTS_ENV` is unset.
    """
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as e:
        if not trust_artifacts():
            raise _refuse(path, f"it is not a weights-only checkpoint ({str(e).splitlines()[0]})") from e
        _warn_trusted(path)
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, Mapping) else None
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"{path} holds no state_dict")
    return recommender_state_dict(state_dict)


# ---------------------------------------------------------------------------
# Index mapping
# ---------------------------------------------------------------------------


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"global '{module}.{name}' is not allowed")


def load_index_mapping(path: str) -> Dict[str, Dict[Any, int]]:
    """Load ``index_mapping.pkl`` without running code from the file.

    :raises UnsafeArtifactError: when the pickle references a type outside
        the allow-list and :data:`TRUST_ARTIFACTS_ENV` is unset.
    """
    with open(path, "rb") as f:
        try:
            return _RestrictedUnpickler(f).load()
        except pickle.UnpicklingError as e:
            if not trust_artifacts():
                raise _refuse(path, str(e)) from e
    _warn_trusted(path)
    with open(path, "rb") as f:
        return pickle.load(f)
