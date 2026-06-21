"""
Training loop implementation.

``Trainer`` encapsulates the full training lifecycle: one-epoch forward/backward
passes for train and validation, LR scheduling, early stopping, checkpoint
saving, and history tracking.  It is deliberately decoupled from data loading
and model construction so each concern can be tested independently.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from models.base import BrainTumorClassifier
from training.callbacks import EarlyStopping, ModelCheckpoint
from utils.logger import log_epoch_metrics

logger = logging.getLogger(__name__)


class Trainer:
    """
    Encapsulates the full training loop for a ``BrainTumorClassifier``.

    Parameters
    ----------
    model:
        The model to train.
    cfg:
        Parsed configuration object.
    device:
        ``torch.device`` to use.
    class_names:
        Ordered list of class name strings (used in checkpoint metadata).
    """

    def __init__(
        self,
        model: BrainTumorClassifier,
        cfg: Any,
        device: torch.device,
        class_names: List[str],
    ) -> None:
        self.model       = model.to(device)
        self.cfg         = cfg
        self.device      = device
        self.class_names = class_names

        # ── Loss ─────────────────────────────────────────────────────────────
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        # ── Optimiser ────────────────────────────────────────────────────────
        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )

        # ── LR Scheduler ─────────────────────────────────────────────────────
        sched_cfg = cfg.training.scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=sched_cfg.factor,
            patience=sched_cfg.patience,
            min_lr=sched_cfg.min_lr
           
        )

        # ── Output paths ─────────────────────────────────────────────────────
        out_base  = Path(cfg.output.base_dir)
        model_dir = out_base / "models"
        model_dir.mkdir(parents=True, exist_ok=True)

        # ── Callbacks ────────────────────────────────────────────────────────
        es_cfg = cfg.training.early_stopping
        self.early_stopping  = EarlyStopping(
            patience=es_cfg.patience,
            min_delta=es_cfg.min_delta,
        )
        self.checkpoint = ModelCheckpoint(
            save_path=model_dir / cfg.output.model_filename,
            cfg=cfg,
        )

        # ── History ──────────────────────────────────────────────────────────
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss":   [],
            "val_acc":    [],
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _train_one_epoch(self, loader: DataLoader) -> float:
        """Run one full training epoch and return average loss."""
        self.model.train()
        running_loss = 0.0
        n_samples    = 0

        for batch_idx, (images, labels, _) in enumerate(loader):
            images: Tensor = images.to(self.device, non_blocking=True)
            labels: Tensor = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(images)
            loss   = self.criterion(logits, labels)
            loss.backward()

            # Gradient clipping (stability)
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            batch_size    = images.size(0)
            running_loss += loss.item() * batch_size
            n_samples    += batch_size

        return running_loss / max(n_samples, 1)

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> Tuple[float, float]:
        """Run validation and return (avg_loss, accuracy)."""
        self.model.eval()
        running_loss = 0.0
        correct      = 0
        n_samples    = 0

        for images, labels, _ in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            logits = self.model(images)
            loss   = self.criterion(logits, labels)

            preds  = logits.argmax(dim=1)
            batch_size    = images.size(0)
            running_loss += loss.item() * batch_size
            correct      += (preds == labels).sum().item()
            n_samples    += batch_size

        avg_loss = running_loss / max(n_samples, 1)
        accuracy = correct      / max(n_samples, 1)
        return avg_loss, accuracy

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
    ) -> Dict[str, List[float]]:
        """
        Execute the full training loop.

        Parameters
        ----------
        train_loader:
            DataLoader for the training set.
        val_loader:
            DataLoader for the validation set.

        Returns
        -------
        dict
            Training history with keys ``"train_loss"``, ``"val_loss"``,
            ``"val_acc"``.
        """
        total_epochs = self.cfg.training.epochs
        logger.info("Starting training  |  epochs=%d  |  device=%s", total_epochs, self.device)
        logger.info("Model: %s", self.model.get_model_info())

        for epoch in range(1, total_epochs + 1):
            t0 = time.perf_counter()

            train_loss         = self._train_one_epoch(train_loader)
            val_loss, val_acc  = self._validate(val_loader)
            elapsed            = time.perf_counter() - t0

            # Step scheduler on val loss
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]["lr"]

            # Step checkpoint (returns True if improved)
            is_best = self.checkpoint.step(
                val_loss    = val_loss,
                val_acc     = val_acc,
                epoch       = epoch,
                model       = self.model,
                optimizer   = self.optimizer,
                scheduler   = self.scheduler,
                class_names = self.class_names,
            )

            # Record history
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            log_epoch_metrics(
                logger       = logger,
                epoch        = epoch,
                total_epochs = total_epochs,
                train_loss   = train_loss,
                val_loss     = val_loss,
                val_acc      = val_acc,
                lr           = current_lr,
                is_best      = is_best,
            )
            logger.debug("  epoch time: %.1fs", elapsed)

            # Early stopping
            if self.early_stopping.step(val_loss):
                logger.info("Training stopped at epoch %d.", epoch)
                break

        logger.info(
            "Training complete. Best val_loss=%.4f at epoch %d.",
            self.checkpoint.best_loss,
            self.checkpoint.best_epoch,
        )
        return self.history

    def load_best_checkpoint(self) -> None:
        """
        Load the best saved weights back into ``self.model`` in-place.

        Call this before running the final test-set evaluation so the model
        being evaluated is the best checkpoint, not the last epoch's weights.
        """
        ckpt_path = (
            Path(self.cfg.output.base_dir)
            / "models"
            / self.cfg.output.model_filename
        )
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"No checkpoint found at {ckpt_path}. "
                "Make sure training completed successfully."
            )
        checkpoint = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        logger.info(
            "Loaded best checkpoint from epoch %d  (val_loss=%.4f)",
            checkpoint["epoch"],
            checkpoint["val_loss"],
        )
