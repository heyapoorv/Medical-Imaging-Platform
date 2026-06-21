"""
ResNet50-based brain tumour classifier.

Loads a ResNet50 pretrained on ImageNet, replaces the fully-connected head with
a linear layer for ``num_classes`` outputs, and exposes the hooks required by
``BrainTumorClassifier`` (Grad-CAM target layer, backbone freeze).
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor
from torchvision import models
from torchvision.models import ResNet50_Weights

from models.base import BrainTumorClassifier


class ResNet50Classifier(BrainTumorClassifier):
    """
    ResNet-50 fine-tuned for brain tumour classification.

    The backbone is a standard ``torchvision.models.resnet50`` with all layers
    intact.  Only the final ``fc`` layer is replaced to match ``num_classes``.
    A ``Dropout`` layer is inserted before the linear head for regularisation.

    Parameters
    ----------
    num_classes:
        Number of output classes (default: 4).
    pretrained:
        Load ImageNet-1K weights when ``True`` (strongly recommended).
    dropout_rate:
        Dropout probability applied between the pooled features and the
        classification head.
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__(num_classes=num_classes, model_name="resnet50")

        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet50(weights=weights)

        # Replace the final classification head
        in_features: int = backbone.fc.in_features  # 2048 for ResNet50
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )

        # Store sub-modules as named attributes for easy access
        self.backbone = backbone

    # ── BrainTumorClassifier interface ───────────────────────────────────────

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass – returns raw logits of shape ``(N, num_classes)``."""
        return self.backbone(x)

    def get_target_layer(self) -> nn.Module:
        """
        Return the last residual block's final conv – the standard Grad-CAM
        target for ResNet architectures.
        """
        return self.backbone.layer4[-1].conv3

    def freeze_backbone(self, freeze: bool = True) -> None:
        """
        Freeze or unfreeze all backbone layers except the final fc head.

        Useful for two-stage fine-tuning:

        1. Freeze backbone → train head only for a few epochs.
        2. Unfreeze → train end-to-end with a lower LR.
        """
        for name, param in self.backbone.named_parameters():
            if not name.startswith("fc"):
                param.requires_grad = not freeze
