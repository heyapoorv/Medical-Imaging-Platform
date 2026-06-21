"""
EfficientNet-B3 brain tumour classifier.

Loads EfficientNet-B3 pretrained on ImageNet, replaces the ``classifier``
head with a Dropout + Linear layer for ``num_classes`` outputs.

EfficientNet-B3 operates best at 300×300 input resolution.  The YAML config
for this model sets ``image_size: 300`` accordingly.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor
from torchvision import models
from torchvision.models import EfficientNet_B3_Weights

from models.base import BrainTumorClassifier


class EfficientNetB3Classifier(BrainTumorClassifier):
    """
    EfficientNet-B3 fine-tuned for brain tumour classification.

    EfficientNet scales width, depth, and resolution jointly with a compound
    coefficient, offering an excellent accuracy/parameter trade-off.  B3 is a
    practical sweet-spot: ~12M parameters with strong accuracy.

    Parameters
    ----------
    num_classes:
        Number of output classes (default: 4).
    pretrained:
        Load ImageNet-1K weights when ``True``.
    dropout_rate:
        Dropout probability applied before the linear classifier head.
        EfficientNet already has a built-in dropout; this adds an extra layer.
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__(num_classes=num_classes, model_name="efficientnet_b3")

        weights  = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b3(weights=weights)

        # EfficientNet uses `classifier` = [Dropout, Linear]
        in_features: int = backbone.classifier[1].in_features  # 1536 for B3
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
        Return the last convolutional block – standard Grad-CAM target for
        EfficientNet architectures.
        """
        # features[-1] is the last ConvBNActivation block
        return self.backbone.features[-1]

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
