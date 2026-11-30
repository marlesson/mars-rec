"""Tests for ``entrypoint.sh`` (the container entrypoint) with fake ``mars-rec`` and ``gcloud``."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FAKE_BIN = Path(__file__).parent / "_fixtures" / "bin"
pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="entrypoint.sh needs bash"
)

FAKE_MARS_REC = """#!/usr/bin/env python3
import json, os, sys
os.makedirs(os.path.join(os.environ["OUTPUT_PATH"], "models"), exist_ok=True)
open(os.path.join(os.environ["OUTPUT_PATH"], "models", "run.txt"), "w").write("trained")
keys = ["OUTPUT_PATH", "MARS_REC_CHECKPOINT_URI", "AIP_CHECKPOINT_DIR"]
json.dump({"args": sys.argv[1:], "env": {k: os.environ.get(k) for k in keys}}, open(os.environ["FAKE_MARS_REC_OUT"], "w"))
sys.exit(int(os.environ.get("FAKE_MARS_REC_EXIT", "0")))
"""


@pytest.fixture
def container(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "mars-rec").write_text(FAKE_MARS_REC)
    (bin_dir / "mars-rec").chmod(0o755)
    gcs = tmp_path / "gcs"
    gcs.mkdir()
    base_env = {
        "PATH": f"{bin_dir}{os.pathsep}{FAKE_BIN}{os.pathsep}{os.environ['PATH']}",
        "CONTAINER_OUTPUT_PATH": str(tmp_path / "app_output"),
        "FAKE_MARS_REC_OUT": str(tmp_path / "mars_rec.json"),
        "FAKE_GCS_ROOT": str(gcs),
        "FAKE_GCLOUD_LOG": str(tmp_path / "gcloud.log"),
    }

    def run(*args, **env):
        result = subprocess.run(
            ["bash", str(ROOT / "entrypoint.sh"), *args],
            env={**base_env, **{k: v for k, v in env.items() if v is not None}},
            capture_output=True,
            text=True,
        )
        seen = json.loads((tmp_path / "mars_rec.json").read_text())
        log = tmp_path / "gcloud.log"
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, seen, calls, gcs

    return run


ARGS = ("run", "supervised", "--project", "examples.synthetic.config.synthetic", "--resume")


def test_checkpoint_uri_derived_from_gcs_model_dir(container):
    result, seen, _, _ = container(*ARGS, AIP_MODEL_DIR="gs://bucket/training-jobs/job1/")
    assert result.returncode == 0, result.stderr
    assert seen["env"]["MARS_REC_CHECKPOINT_URI"] == "gs://bucket/training-jobs/job1/checkpoints"
    assert seen["args"] == list(ARGS)
    assert "Resume checkpoints (--resume): gs://bucket/training-jobs/job1/checkpoints" in result.stdout


@pytest.mark.parametrize(
    "env, expected",
    [
        ({"MARS_REC_CHECKPOINT_URI": "gs://other/ckpt"}, "gs://other/ckpt"),  # explicit value kept
        ({"AIP_CHECKPOINT_DIR": "gs://bucket/base/checkpoints/"}, None),  # Vertex's own dir is used by the code
    ],
)
def test_explicit_checkpoint_locations_are_kept(container, env, expected):
    _, seen, _, _ = container(*ARGS, AIP_MODEL_DIR="gs://bucket/job1", **env)
    assert seen["env"]["MARS_REC_CHECKPOINT_URI"] == expected


def test_no_checkpoint_uri_without_gcs_model_dir(container):
    result, seen, calls, _ = container(*ARGS)
    assert result.returncode == 0
    assert seen["env"]["MARS_REC_CHECKPOINT_URI"] is None
    assert calls == []


def test_failed_run_keeps_its_exit_code_and_still_uploads(container):
    result, _, calls, gcs = container(*ARGS, AIP_MODEL_DIR="gs://bucket/job1", FAKE_MARS_REC_EXIT="30")
    assert result.returncode == 30
    assert "mars-rec exited with 30" in result.stdout
    assert ["storage", "cp", "-r"] == calls[-1][:3]
    assert (gcs / "bucket" / "job1" / "app_output" / "models" / "run.txt").read_text() == "trained"
