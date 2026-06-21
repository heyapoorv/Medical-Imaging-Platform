"""
Structured logging utilities.

Provides a logger that writes human-readable output to the console and,
optionally, newline-delimited JSON records to a rotating log file so that
epoch metrics can be machine-parsed downstream (e.g. by MLflow or a dashboard).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Optional


# ── Formatters ───────────────────────────────────────────────────────────────

class _HumanFormatter(logging.Formatter):
    """Coloured, human-readable console formatter."""

    _COLOURS = {
        logging.DEBUG:    "\033[36m",   # cyan
        logging.INFO:     "\033[32m",   # green
        logging.WARNING:  "\033[33m",   # yellow
        logging.ERROR:    "\033[31m",   # red
        logging.CRITICAL: "\033[35m",   # magenta
    }
    _RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        colour = self._COLOURS.get(record.levelno, "")
        ts = datetime.now().strftime("%H:%M:%S")
        return (
            f"{colour}[{ts}] [{record.levelname:8s}] {record.name}: "
            f"{record.getMessage()}{self._RESET}"
        )


class _JSONFormatter(logging.Formatter):
    """Newline-delimited JSON formatter for machine consumption."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # If the caller attached extra structured fields, include them.
        for key, value in record.__dict__.items():
            if key.startswith("metric_"):
                payload[key[len("metric_"):]] = value
        return json.dumps(payload)


# ── Public API ───────────────────────────────────────────────────────────────

def get_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """
    Build (or retrieve) a named logger with console + optional file handlers.

    Parameters
    ----------
    name:
        Logger name (typically ``__name__`` of the calling module).
    level:
        Logging level string – ``"DEBUG"``, ``"INFO"``, ``"WARNING"``, etc.
    log_file:
        If provided, attach a ``RotatingFileHandler`` writing JSON lines to
        this path.  The file's parent directory is created automatically.

    Returns
    -------
    logging.Logger
        Configured logger instance (idempotent – calling twice returns the
        same logger without duplicating handlers).
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Already configured – avoid duplicate handlers on re-import.
        return logger

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(numeric_level)
    ch.setFormatter(_HumanFormatter())
    logger.addHandler(ch)

    # File handler (JSON)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=3,
            encoding="utf-8",
        )
        fh.setLevel(numeric_level)
        fh.setFormatter(_JSONFormatter())
        logger.addHandler(fh)

    logger.propagate = False
    return logger


def log_epoch_metrics(
    logger: logging.Logger,
    epoch: int,
    total_epochs: int,
    train_loss: float,
    val_loss: float,
    val_acc: float,
    lr: float,
    is_best: bool = False,
) -> None:
    """
    Emit a structured log record for one training epoch.

    The record is human-readable on the console and includes metric_ prefixed
    attributes that the JSON file handler serialises into structured fields.
    """
    best_marker = " ★ BEST" if is_best else ""
    logger.info(
        "Epoch [%02d/%02d]  train_loss=%.4f  val_loss=%.4f  "
        "val_acc=%.4f  lr=%.2e%s",
        epoch,
        total_epochs,
        train_loss,
        val_loss,
        val_acc,
        lr,
        best_marker,
        extra={
            "metric_epoch": epoch,
            "metric_train_loss": train_loss,
            "metric_val_loss": val_loss,
            "metric_val_acc": val_acc,
            "metric_lr": lr,
            "metric_is_best": is_best,
        },
    )
