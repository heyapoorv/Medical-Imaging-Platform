"""
DenseNet-121 brain tumour classifier.

Loads DenseNet-121 pretrained on ImageNet, replaces the ``classifier`` head
with a Dropout + Linear layer for ``num_classes`` outputs, and exposes the
standard ``BrainTumorClassifier`` interface (Grad-CAM target, freeze).
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor
from torchvision import models
from torchvision.models import DenseNet121_Weights

from models.base import BrainTumorClassifier


class DenseNet121Classifier(BrainTumorClassifier):
    """
    DenseNet-121 fine-tuned for brain tumour classification.

    DenseNet's dense connectivity (each layer receives feature maps from all
    previous layers) makes it very parameter-efficient and well-suited for
    medical imaging where data may be limited.

    Parameters
    ----------
    num_classes:
        Number of output classes (default: 4).
    pretrained:
        Load ImageNet-1K weights when ``True``.
    dropout_rate:
        Dropout probability applied before the linear classifier head.
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__(num_classes=num_classes, model_name="densenet121")

        weights  = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.densenet121(weights=weights)

        # DenseNet uses `classifier` (a single Linear) as the head
        in_features: int = backbone.classifier.in_features  # 1024
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )
        self.backbone = backbone

    # ── BrainTumorClassifier interface ───────────────────────────────────────

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass – returns raw logits of shape ``(N, num_classes)``."""
        return self.backbone(x)

    def get_target_layer(self) -> nn.Module:
        """
        Return the last dense block's final normalisation layer – the standard
        Grad-CAM target for DenseNet architectures.
        """
        return self.backbone.features.denseblock4.denselayer16.conv2

    def freeze_backbone(self, freeze: bool = True) -> None:
        """
        Freeze or unfreeze all backbone layers except the classifier head.

        Parameters
        ----------
        freeze:
            ``True`` to freeze; ``False`` to unfreeze for end-to-end tuning.
        """
        for name, param in self.backbone.named_parameters():
            if not name.startswith("classifier"):
                param.requires_grad = not freeze
