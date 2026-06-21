"""
Swin Transformer Tiny brain tumour classifier.

Loads Swin-T pretrained on ImageNet-1K, replaces the ``head`` linear layer
for ``num_classes`` outputs.

Swin Transformer uses shifted-window self-attention which produces hierarchical
feature maps – unlike ViT it is CNN-like in resolution and more naturally
compatible with standard Grad-CAM.

Swin-T expects 224×224 inputs (7×7 window, 32×32 patch stride).
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor
from torchvision import models
from torchvision.models import Swin_T_Weights

from models.base import BrainTumorClassifier


class SwinTClassifier(BrainTumorClassifier):
    """
    Swin Transformer Tiny fine-tuned for brain tumour classification.

    Swin-T (~28M parameters) is a strong baseline that bridges CNNs and
    transformers: hierarchical feature maps with local window attention make it
    both accurate and compatible with spatial interpretability tools.

    Parameters
    ----------
    num_classes:
        Number of output classes (default: 4).
    pretrained:
        Load ImageNet-1K weights when ``True``.
    dropout_rate:
        Dropout probability applied before the final linear head.
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__(num_classes=num_classes, model_name="swin_t")

        weights  = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.swin_t(weights=weights)

        # backbone.head is a single Linear layer
        in_features: int = backbone.head.in_features  # 768 for Swin-T
        backbone.head = nn.Sequential(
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
        Return the last stage's last Swin block – a natural Grad-CAM target
        because Swin's hierarchical output has spatial structure.
        """
        # backbone.features[-1] is the last PatchMerging/Stage module
        return self.backbone.features[-1]

    def freeze_backbone(self, freeze: bool = True) -> None:
        """
        Freeze or unfreeze all backbone parameters except the head.

        Parameters
        ----------
        freeze:
            ``True`` to freeze; ``False`` to unfreeze for end-to-end tuning.
        """
        for name, param in self.backbone.named_parameters():
            if not name.startswith("head"):
                param.requires_grad = not freeze
