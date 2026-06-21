"""
Checkpoint save/load utilities.

Centralises all checkpoint I/O so the rest of the pipeline (Trainer, predict.py,
feature extractor) share a single, consistent format.

Checkpoint schema
-----------------
Every ``.pth`` file written by this module contains::

    {
        # ── Identity ────────────────────────────────────────────────────────
        "model_name":  str,           # Registry key, e.g. "resnet50"
        "timestamp":   str,           # ISO-8601 UTC, e.g. "2026-06-21T07:00:00Z"
        "epoch":       int,           # Epoch at which this was the best val_loss

        # ── Validation-epoch metrics (quick-access) ──────────────────────────
        "val_loss":    float,
        "val_acc":     float,

        # ── Full test-set metrics (populated after evaluation) ────────────────
        "accuracy":    float | None,
        "precision":   float | None,
        "recall":      float | None,
        "f1":          float | None,
        "roc_auc":     float | None,

        # ── Data / class info ────────────────────────────────────────────────
        "class_names": list[str],
        "num_classes": int,

        # ── Serialised config (full YAML dict for reproducibility) ────────────
        "config":      dict,

        # ── State dicts ──────────────────────────────────────────────────────
        "model_state": OrderedDict,   # nn.Module.state_dict()
        "optimizer_state": OrderedDict | None,
        "sched_state": OrderedDict | None,
    }

Qdrant / retrieval integration notes
-------------------------------------
When embedding extraction is added, embeddings are stored separately as
``outputs/embeddings/<model_name>/embeddings.npy`` (shape: N × D).
The checkpoint file itself does NOT embed raw vectors to keep file sizes small.
The registry at ``outputs/reports/model_registry.json`` links checkpoints to
their embedding directories so a retrieval system can locate both.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from models.base import BrainTumorClassifier

logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _now_utc() -> str:
    """Return current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cfg_to_dict(cfg: Any) -> Dict[str, Any]:
    """
    Recursively convert a config ``_Namespace`` (or plain dict) to a JSON-safe
    plain dict so it can be embedded in a checkpoint.
    """
    if isinstance(cfg, dict):
        return {k: _cfg_to_dict(v) for k, v in cfg.items()}
    if hasattr(cfg, "__dict__"):
        return {k: _cfg_to_dict(v) for k, v in vars(cfg).items()}
    return cfg


# ── Public API ────────────────────────────────────────────────────────────────

def save_checkpoint(
    *,
    path:          Path | str,
    model:         BrainTumorClassifier,
    epoch:         int,
    val_loss:      float,
    val_acc:       float,
    class_names:   List[str],
    cfg:           Any,
    optimizer:     Optional[torch.optim.Optimizer] = None,
    scheduler:     Optional[Any]                   = None,
    # Test-set metrics – populated by train.py after evaluation
    accuracy:      Optional[float] = None,
    precision:     Optional[float] = None,
    recall:        Optional[float] = None,
    f1:            Optional[float] = None,
    roc_auc:       Optional[float] = None,
) -> Path:
    """
    Serialise a ``BrainTumorClassifier`` checkpoint to disk.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint: Dict[str, Any] = {
        # Identity
        "model_name":  model.model_name,
        "timestamp":   _now_utc(),
        "epoch":       epoch,
        # Validation metrics
        "val_loss":    val_loss,
        "val_acc":     val_acc,
        # Test-set metrics (may be None until evaluation runs)
        "accuracy":    accuracy,
        "precision":   precision,
        "recall":      recall,
        "f1":          f1,
        "roc_auc":     roc_auc,
        # Data / class info
        "class_names": class_names,
        "num_classes": len(class_names),
        # Reproducibility
        "config":      _cfg_to_dict(cfg),
        # State dicts
        "model_state":     model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "sched_state":     scheduler.state_dict() if scheduler is not None else None,
    }

    torch.save(checkpoint, path)
    logger.info(
        "Checkpoint saved → %s  (epoch=%d  val_loss=%.4f  val_acc=%.4f)",
        path, epoch, val_loss, val_acc,
    )
    return path


def load_checkpoint(
    path:   Path | str,
    device: torch.device | str = "cpu",
) -> Dict[str, Any]:
    """
    Load a checkpoint dict from disk without reconstructing the model.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    logger.info(
        "Checkpoint loaded ← %s  (model=%s  epoch=%d  val_acc=%.4f)",
        path,
        ckpt.get("model_name", "?"),
        ckpt.get("epoch", -1),
        ckpt.get("val_acc", float("nan")),
    )
    return ckpt


def load_model_for_inference(
    path:   Path | str,
    device: torch.device | str = "cpu",
) -> tuple[BrainTumorClassifier, Dict[str, Any]]:
    """
    Reconstruct the correct model architecture from a checkpoint and load its
    weights, ready for inference.
    """
    device = torch.device(device) if isinstance(device, str) else device
    ckpt   = load_checkpoint(path, device=device)

    model_name  = ckpt["model_name"]
    num_classes = ckpt.get("num_classes", len(ckpt.get("class_names", [])))

    # Lazy-import through the registry so the correct subclass is returned
    from models.factory import _REGISTRY
    if model_name not in _REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}' in checkpoint.  "
            f"Available: {list(_REGISTRY.keys())}"
        )

    cls_loader, _ = _REGISTRY[model_name]
    cls = cls_loader()
    model: BrainTumorClassifier = cls(num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    logger.info(
        "Model '%s' reconstructed and loaded from checkpoint (epoch=%d).",
        model_name, ckpt.get("epoch", -1),
    )
    return model, ckpt


def update_checkpoint_metrics(
    path:      Path | str,
    accuracy:  float,
    precision: float,
    recall:    float,
    f1:        float,
    roc_auc:   float,
    device:    torch.device | str = "cpu",
) -> None:
    """
    Re-open an existing checkpoint and write test-set metrics into it in-place.
    """
    ckpt = load_checkpoint(path, device=device)
    ckpt.update({
        "accuracy":  accuracy,
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "roc_auc":   roc_auc,
    })
    torch.save(ckpt, path)
    logger.info(
        "Checkpoint metrics updated → %s  (acc=%.4f  f1=%.4f  roc_auc=%.4f)",
        path, accuracy, f1, roc_auc,
    )


def register_model(
    registry_path: Path | str,
    model_name: str,
    checkpoint_path: str,
    accuracy: float,
    f1: float,
    roc_auc: float,
    parameter_count: int,
    model_size_mb: float,
) -> None:
    """
    Register the model metrics and metadata in the central registry JSON file.
    """
    registry_path = Path(registry_path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    
    registry = {}
    if registry_path.exists():
        try:
            with open(registry_path, "r", encoding="utf-8") as f:
                registry = json.load(f)
        except Exception as e:
            logger.warning("Could not read registry, starting fresh: %s", e)
            
    if not isinstance(registry, dict):
        registry = {}
        
    registry[model_name] = {
        "model_name": model_name,
        "checkpoint_path": str(checkpoint_path),
        "accuracy": accuracy,
        "f1": f1,
        "roc_auc": roc_auc,
        "parameter_count": parameter_count,
        "model_size_mb": model_size_mb,
        "training_date": _now_utc(),
    }
    
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    logger.info("Model registered in registry → %s", registry_path)
