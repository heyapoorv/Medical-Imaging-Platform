"""
Training callbacks: EarlyStopping and ModelCheckpoint.

Both callbacks follow a simple ``step(metric) -> bool`` API so they can be
composed easily inside the training loop without tight coupling to ``Trainer``.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ── EarlyStopping ─────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Stop training when a monitored metric stops improving.

    Monitors the *validation loss* by default (lower is better).

    Parameters
    ----------
    patience:
        Number of epochs with no improvement after which training is stopped.
    min_delta:
        Minimum change to qualify as an improvement.
    """

    def __init__(self, patience: int = 10, min_delta: float = 1e-4) -> None:
        self.patience  = patience
        self.min_delta = min_delta

        self._best_loss: float     = float("inf")
        self._counter:   int       = 0
        self._stopped:   bool      = False

    @property
    def should_stop(self) -> bool:
        """``True`` after patience has been exhausted."""
        return self._stopped

    @property
    def counter(self) -> int:
        """Number of epochs since last improvement."""
        return self._counter

    def step(self, val_loss: float) -> bool:
        """
        Update internal state and return ``True`` when training should stop.

        Parameters
        ----------
        val_loss:
            Validation loss for the current epoch.

        Returns
        -------
        bool
            ``True`` → stop training; ``False`` → continue.
        """
        improvement = self._best_loss - val_loss

        if improvement >= self.min_delta:
            self._best_loss = val_loss
            self._counter   = 0
        else:
            self._counter += 1
            logger.debug(
                "EarlyStopping: no improvement for %d/%d epochs.",
                self._counter,
                self.patience,
            )
            if self._counter >= self.patience:
                logger.warning(
                    "Early stopping triggered after %d epochs without improvement.",
                    self.patience,
                )
                self._stopped = True

        return self._stopped

    def reset(self) -> None:
        """Reset internal state (useful when resuming from a checkpoint)."""
        self._best_loss = float("inf")
        self._counter   = 0
        self._stopped   = False


# ── ModelCheckpoint ───────────────────────────────────────────────────────────

class ModelCheckpoint:
    """
    Save the model whenever the monitored metric improves.

    The saved checkpoint is a plain ``state_dict`` dict augmented with
    training metadata so it can be fully restored::

        {
            "epoch":       int,
            "model_state": OrderedDict,
            "optim_state": OrderedDict,
            "sched_state": OrderedDict | None,
            "val_loss":    float,
            "val_acc":     float,
            "class_names": list[str],
            "model_name":  str,
        }

    Parameters
    ----------
    save_path:
        File path where the best checkpoint is written (e.g.
        ``outputs/models/best_resnet50.pth``).
    min_delta:
        Minimum improvement required to overwrite the checkpoint.
    """

    def __init__(self, save_path: Path | str, cfg: Optional[Any] = None, min_delta: float = 1e-4) -> None:
        self.save_path = Path(save_path)
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_delta = min_delta
        self.cfg       = cfg

        self._best_loss: float = float("inf")
        self._best_epoch: int  = 0

    @property
    def best_loss(self) -> float:
        return self._best_loss

    @property
    def best_epoch(self) -> int:
        return self._best_epoch

    def step(
        self,
        val_loss: float,
        val_acc: float,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[object] = None,
        class_names: Optional[list] = None,
    ) -> bool:
        """
        Conditionally save a checkpoint.

        Parameters
        ----------
        val_loss:
            Validation loss for the current epoch.
        val_acc:
            Validation accuracy for the current epoch.
        epoch:
            Current epoch number (1-indexed).
        model:
            The model to serialise.
        optimizer:
            Optimizer whose state is saved for resuming.
        scheduler:
            LR scheduler (optional).
        class_names:
            Ordered list of class name strings.

        Returns
        -------
        bool
            ``True`` if this epoch produced a new best checkpoint.
        """
        if val_loss < (self._best_loss - self.min_delta):
            self._best_loss  = val_loss
            self._best_epoch = epoch

            from utils.checkpoint import save_checkpoint
            save_checkpoint(
                path=self.save_path,
                model=model,
                epoch=epoch,
                val_loss=val_loss,
                val_acc=val_acc,
                class_names=class_names or [],
                cfg=self.cfg,
                optimizer=optimizer,
                scheduler=scheduler,
            )
            return True

        return False
