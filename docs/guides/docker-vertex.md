# Docker & Vertex AI

The `Makefile` wraps the Docker and Google Cloud workflows. Run `make help` to list every target.

## Local Docker

```bash
# Build (always linux/amd64; default base pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime)
make docker-build

# CPU-only base image
make docker-build BASE_IMAGE=python:3.12-slim

# Train inside the container (./output is mounted at /app/output)
make docker-run ARGS="--project examples.movielens.config.movielens \
  --recommender-module-class examples.movielens.model.MovieLensNCF --epochs 5 --device cpu"

# Train on an external dataset (local file, gs:// or http(s)://)
make docker-run-data DATA=./my_dataset.tar.gz ARGS="--project ... --no-cache"

# Smoke test
make docker-test
```

The entrypoint (`entrypoint.sh`) downloads `DATA_URI` before training. It can also mirror
`DATASET_GCS_PREFIX` into the dataset directory and upload artifacts to `AIP_MODEL_DIR`
afterwards. See [Configuration](configuration.md).

## Google Cloud setup

Set `GCP_PROJECT` and `GCS_BUCKET` in a local `.env` (see [Configuration](configuration.md)), then:

```bash
make gcp-setup         # authenticate Docker with Artifact Registry (one-time)
make gcp-create-repo   # create the Artifact Registry repository (one-time)
make docker-push       # buildx --platform linux/amd64 --push
# or build remotely:
make gcp-submit
```

## Vertex AI Custom Training

```bash
make vertex-run ARGS="--project examples.movielens.config.movielens \
  --recommender-module-class examples.movielens.model.MovieLensNCF \
  --epochs 10 --batch-size 256 --device cuda --no-cache"
```

`ARGS` is split like a shell command line, so wrap JSON-valued options in single quotes:

```bash
make vertex-run ARGS="--project examples.movielens100k_slate.config.movielens100k_slate \
  --recommender-module-class examples.movielens100k_slate.model.ML100KSlateRanker \
  --recommender-extra-params '{\"n_factors\": 32, \"genre_dim\": 19, \"hidden_size\": 64}' \
  --loss-function bce_logits --epochs 2 --device cuda"
```

| Variable | Default | Description |
|---|---|---|
| `MACHINE_TYPE` | `g2-standard-4` | Vertex machine type |
| `GPU_TYPE` / `GPU_COUNT` | `NVIDIA_L4` / `1` | Accelerator |
| `SPOT` | `1` | Use Spot VMs |
| `DATA_URI` | — | Dataset to download before training |
| `DATASET_GCS_PREFIX` | — | GCS prefix mirrored into the dataset directory (e.g. precomputed embeddings) |
| `JOB_NAME` | `mars-rec-<timestamp>` | Job display name |

Artifacts are uploaded to `$GCS_BUCKET/training-jobs/$JOB_NAME/`.

The upload also runs when training fails, so logs and partial outputs are available to debug it.
The job keeps the `mars-rec` exit code.

### Spot preemption and `--resume`

Spot VMs (`SPOT=1`, the default) can be preempted. Vertex AI then restarts the job on a new VM with an
empty disk, and your code runs again from the start. Add `--resume` to make the restarted job continue
from the last finished epoch instead of starting over:

```bash
make vertex-run ARGS="--project examples.movielens.config.movielens \
  --recommender-module-class examples.movielens.model.MovieLensNCF \
  --epochs 50 --device cuda --resume"
```

With a GCS `AIP_MODEL_DIR`, the entrypoint sets `MARS_REC_CHECKPOINT_URI=<AIP_MODEL_DIR>/checkpoints`.
After every epoch the run directory is mirrored to `<checkpoints>/<task_id>/`. A restarted job finds no
local `last.ckpt`, restores the run from there and resumes. The copy is deleted when the run succeeds.
If the job sets `baseOutputDirectory`, Vertex's own `AIP_CHECKPOINT_DIR` is used instead.

!!! note
    The first epoch of a restarted job comes after the last *mirrored* epoch. Work done since that
    upload is redone. Each upload sends only the files that changed (`gcloud storage rsync`), mostly
    `last.ckpt`. A failed upload is logged and never stops training.

## Getting models back

```bash
make vertex-list-jobs
make vertex-download-model JOB_NAME=mars-rec-20260428-120000
make vertex-download-model JOB_NAME=... TASK_ID=SupervisedModelTraining____128____1a162d4e79
```

The download recreates the local `output/models/` layout, so `mars-rec predict` and
`mars-rec evaluate --task-id ...` work without further setup.
