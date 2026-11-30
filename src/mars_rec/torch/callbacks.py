"""Reusable PyTorch Lightning callbacks for the framework's training loop."""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Optional

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint


class DynamicNegativeMiningCallback(pl.Callback):
    """Inject the live model into a DNS-style sampler at train start.

    Several negative samplers in :mod:`mars_rec.data.dataset` (notably
    :class:`InteractionsWithDynamicNegativeMiningDataset`) need access to
    the *current* model to score candidate negatives and pick the highest-
    scoring miss. The sampler exposes a ``set_model(model, device)`` method
    for this purpose.

    Without this callback the sampler runs the uniform-fallback path
    silently (the model is never injected, ``self._model`` stays ``None``,
    and every negative is drawn uniformly). The training run looks normal
    but the DNS strategy degenerates to plain random sampling.

    Behaviour: at ``on_train_start`` (and again at ``on_validation_start``
    for safety), traverse the train and val dataloaders, find any wrapped
    Dataset that exposes ``set_model``, and inject the LightningModule's
    underlying recommender plus the trainer's root device.

    Idempotent — re-injecting the same model is a no-op for the sampler,
    but lets us cover both fresh runs and ``trainer.fit(ckpt_path=...)``
    resume scenarios where the dataloaders are rebuilt.
    """

    def _inject(self, dataloader, model, device) -> None:
        if dataloader is None:
            return
        candidates = dataloader if isinstance(dataloader, (list, tuple)) else [dataloader]
        for dl in candidates:
            ds = getattr(dl, "dataset", None)
            if ds is None:
                continue
            setter = getattr(ds, "set_model", None)
            if callable(setter):
                setter(model, device)

    def _resolve_model(self, pl_module: pl.LightningModule):
        # The recommender module is wrapped inside our LightningModule;
        # fall back to the LightningModule itself when the attribute name
        # differs (subclasses).
        for attr in ("recommender_module", "model", "module"):
            m = getattr(pl_module, attr, None)
            if m is not None:
                return m
        return pl_module

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        device = str(trainer.strategy.root_device) if trainer.strategy.root_device else "cpu"
        model = self._resolve_model(pl_module)
        self._inject(trainer.train_dataloader, model, device)

    def on_validation_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        device = str(trainer.strategy.root_device) if trainer.strategy.root_device else "cpu"
        model = self._resolve_model(pl_module)
        self._inject(trainer.val_dataloaders, model, device)


class NegativeSamplerEpochCallback(pl.Callback):
    """Call ``set_epoch(epoch)`` on the training dataset at the start of every epoch.

    Epoch-dependent negative samplers (``CurriculumNegativeSampler``) read
    the epoch to set their difficulty. Without this callback the curriculum
    never advances past epoch 0. DataLoader workers are recreated every epoch
    (not persistent), so they receive the updated sampler.
    """

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        dataloader = trainer.train_dataloader
        for dl in dataloader if isinstance(dataloader, (list, tuple)) else [dataloader]:
            setter = getattr(getattr(dl, "dataset", None), "set_epoch", None)
            if callable(setter):
                setter(trainer.current_epoch)


class LastEpochCheckpoint(ModelCheckpoint):
    """Keeps ``last.ckpt`` (the latest finished epoch) and reports every new save.

    A ``ModelCheckpoint`` with ``monitor=None`` and ``save_top_k=1`` overwrites
    ``<dirpath>/<filename>.ckpt`` after every epoch. ``on_saved(path)`` runs
    once the file is completely written (e.g. to mirror it to durable storage
    with :mod:`mars_rec.utils.checkpoint_sync`), only on the global-zero rank.

    Not ``save_last=True`` on the monitored checkpoint: Lightning only refreshes
    "last" when a top-k checkpoint was saved, so it goes stale as soon as the
    monitored metric stops improving.
    """

    def __init__(self, dirpath: str, filename: str, on_saved: Optional[Callable[[str], None]] = None) -> None:
        super().__init__(dirpath=dirpath, filename=filename, enable_version_counter=False, save_top_k=1, monitor=None)
        self._on_saved = on_saved
        self._last_reported = None

    @property
    def path(self) -> str:
        return os.path.join(self.dirpath, f"{self.filename}{self.FILE_EXTENSION}")

    def _report_if_saved(self, trainer: pl.Trainer) -> None:
        if self._on_saved is None or not trainer.is_global_zero or not os.path.exists(self.path):
            return
        # Changes only when the file is rewritten (not when this hook runs again, e.g. at the
        # end of validation after the save at the end of the training epoch).
        stat = os.stat(self.path)
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp != self._last_reported:
            self._last_reported = stamp
            self._on_saved(self.path)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_train_epoch_end(trainer, pl_module)
        self._report_if_saved(trainer)

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_validation_end(trainer, pl_module)
        self._report_if_saved(trainer)


class RankingValidationCallback(pl.Callback):
    """Log top-k ranking metrics of the validation split at the end of every validation epoch.

    ``evaluate(model) -> {"ndcg@10": ..., ...}`` ranks the validation
    queries with the current model (see
    ``SupervisedModelTraining._validation_ranking_metrics``). Each metric is
    logged as ``val_<name>`` before ``EarlyStopping`` / ``ModelCheckpoint``
    read the monitored value, so they can select epochs by ranking quality
    instead of the pointwise ``val_loss``.

    Runs under ``torch.no_grad`` with every random generator restored, so
    training draws the same numbers as without it. Skipped during the
    sanity check.
    """

    def __init__(self, evaluate: Callable[[Any], Dict[str, float]]) -> None:
        self._evaluate = evaluate

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        import torch

        from mars_rec.model.contract import preserved_random_state

        model = getattr(pl_module, "module", pl_module)
        was_training = model.training
        try:
            with preserved_random_state(), torch.no_grad():
                metrics = self._evaluate(model)
        finally:
            model.train(was_training)
        for name, value in metrics.items():
            pl_module.log(f"val_{name}", float(value), on_step=False, on_epoch=True, prog_bar=name == "ndcg@10")


__all__ = [
    "DynamicNegativeMiningCallback",
    "LastEpochCheckpoint",
    "NegativeSamplerEpochCallback",
    "RankingValidationCallback",
]
