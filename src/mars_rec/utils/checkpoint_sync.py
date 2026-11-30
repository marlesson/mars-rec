"""Mirror the state of a resumable run to durable storage.

``resume=True`` (:attr:`~mars_rec.simulation.training.TorchModelTraining.resume`)
keeps ``model/last.ckpt`` in the run directory. That is enough when the
directory survives the failure (same machine, persistent or shared disk). On
a preemptible VM, such as a Vertex AI Spot job, the restarted job gets a new
VM and an empty local disk. With a checkpoint URI configured, the run is
mirrored there after every epoch and restored from there on the next attempt:

- after each ``last.ckpt`` is written: :func:`push` the run directory to
  ``<uri>/<task_id>/``;
- when an attempt starts without a local ``last.ckpt``: :func:`pull` it back;
- when the run succeeds: :func:`remove` the remote copy.

The URI comes from :data:`CHECKPOINT_URI_ENV` (``MARS_REC_CHECKPOINT_URI``),
else from Vertex AI's ``AIP_CHECKPOINT_DIR``. ``gs://`` URIs use the
``gcloud storage`` CLI (installed in the Docker image). Any other value is a
local or mounted directory. Sync failures are logged and never stop training:
a failed upload only loses the ability to resume from that epoch.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from typing import List, Optional

logger = logging.getLogger(__name__)

CHECKPOINT_URI_ENV = "MARS_REC_CHECKPOINT_URI"
VERTEX_CHECKPOINT_ENV = "AIP_CHECKPOINT_DIR"


def checkpoint_uri() -> Optional[str]:
    """Configured checkpoint base URI, or ``None`` (``MARS_REC_CHECKPOINT_URI``, else ``AIP_CHECKPOINT_DIR``)."""
    uri = os.environ.get(CHECKPOINT_URI_ENV) or os.environ.get(VERTEX_CHECKPOINT_ENV)
    return uri.strip() or None if uri else None


def run_uri(base_uri: str, task_id: str) -> str:
    """Location of one run under the checkpoint base URI."""
    return f"{base_uri.rstrip('/')}/{task_id}"


def _is_gcs(uri: str) -> bool:
    return uri.startswith("gs://")


def _gcloud(args: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["gcloud", "storage", *args], capture_output=True, text=True, check=True)


def push(local_dir: str, uri: str) -> bool:
    """Copy ``local_dir`` to ``uri`` (only changed files for ``gs://``). Returns success."""
    try:
        if _is_gcs(uri):
            _gcloud(["rsync", "--recursive", local_dir, uri])
        else:
            shutil.copytree(local_dir, uri, dirs_exist_ok=True)
        return True
    except (OSError, subprocess.CalledProcessError) as e:
        logger.warning("Could not mirror %s to %s: %s", local_dir, uri, _error_text(e))
        return False


def pull(uri: str, local_dir: str) -> bool:
    """Copy ``uri`` into ``local_dir`` when it exists. Returns whether anything was restored."""
    try:
        if _is_gcs(uri):
            try:
                _gcloud(["ls", f"{uri.rstrip('/')}/"])
            except subprocess.CalledProcessError:
                return False  # nothing stored for this run yet
            os.makedirs(local_dir, exist_ok=True)
            _gcloud(["rsync", "--recursive", uri, local_dir])
        else:
            if not os.path.isdir(uri):
                return False
            shutil.copytree(uri, local_dir, dirs_exist_ok=True)
        return True
    except (OSError, subprocess.CalledProcessError) as e:
        logger.warning("Could not restore %s from %s: %s", local_dir, uri, _error_text(e))
        return False


def remove(uri: str) -> None:
    """Delete the remote copy of a run (best effort)."""
    try:
        if _is_gcs(uri):
            _gcloud(["rm", "--recursive", uri])
        elif os.path.isdir(uri):
            shutil.rmtree(uri)
    except (OSError, subprocess.CalledProcessError) as e:
        logger.warning("Could not delete the checkpoint copy %s: %s", uri, _error_text(e))


def _error_text(e: Exception) -> str:
    if isinstance(e, subprocess.CalledProcessError):
        return (e.stderr or e.stdout or str(e)).strip().splitlines()[-1] if (e.stderr or e.stdout) else str(e)
    return str(e)
