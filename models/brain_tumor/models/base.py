"""
Abstract base class for all brain-tumour classifier models.

Every model variant (ResNet50, DenseNet121, EfficientNet-B3, ViT, Swin)
must subclass ``BrainTumorClassifier`` and implement the abstract methods
below.  This contract lets the training loop, evaluator, and Grad-CAM work
with any backbone without modification.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


class BrainTumorClassifier(ABC, nn.Module):
    """
    Abstract base class for brain-tumour classification models.

    Subclasses must implement:

    * :meth:`forward` – standard PyTorch forward pass.
    * :meth:`get_target_layer` – return the layer used for Grad-CAM.
    * :meth:`freeze_backbone` – freeze/unfreeze backbone parameters.

    Parameters
    ----------
    num_classes:
        Number of output classes.
    model_name:
        Human-readable model identifier (stored for serialisation).
    """

    def __init__(self, num_classes: int, model_name: str) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.model_name  = model_name

    # ── Abstract interface ───────────────────────────────────────────────────

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : Tensor
            Input batch of shape ``(N, C, H, W)``.

        Returns
        -------
        Tensor
            Logits of shape ``(N, num_classes)``.
        """

    @abstractmethod
    def get_target_layer(self) -> nn.Module:
        """
        Return the convolutional layer used as Grad-CAM target.

        This hook lets a future Grad-CAM module work without knowing internal
        backbone details.
        """

    @abstractmethod
    def freeze_backbone(self, freeze: bool = True) -> None:
        """
        Freeze (or unfreeze) the backbone parameters.

        Parameters
        ----------
        freeze:
            When ``True``, set ``requires_grad=False`` on all backbone
            parameters; when ``False``, unfreeze them for fine-tuning.
        """

    # ── Concrete helpers ─────────────────────────────────────────────────────

    @torch.no_grad()
    def predict(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Convenience inference method (softmax probabilities + argmax classes).

        Parameters
        ----------
        x : Tensor
            Input batch of shape ``(N, C, H, W)``.

        Returns
        -------
        probs : Tensor
            Softmax probability tensor of shape ``(N, num_classes)``.
        preds : Tensor
            Predicted class indices of shape ``(N,)``.
        """
        self.eval()
        logits = self(x)
        probs  = torch.softmax(logits, dim=1)
        preds  = torch.argmax(probs, dim=1)
        return probs, preds

    def count_parameters(self) -> Dict[str, int]:
        """Return a dict with total and trainable parameter counts."""
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def model_size_mb(self) -> float:
        """
        Estimate model size in megabytes (parameter tensors only).

        This is the in-memory footprint of the parameter tensors, computed as
        ``total_params × bytes_per_element / 1_048_576``.  For fp32 weights
        each parameter occupies 4 bytes.
        """
        total_bytes = sum(
            p.numel() * p.element_size() for p in self.parameters()
        )
        return total_bytes / (1024 ** 2)

    def get_model_info(self) -> Dict[str, Any]:
        """Return a serialisable summary dictionary for logging/MLflow."""
        param_counts = self.count_parameters()
        return {
            "model_name":    self.model_name,
            "num_classes":   self.num_classes,
            "model_size_mb": round(self.model_size_mb(), 2),
            **param_counts,
        }
