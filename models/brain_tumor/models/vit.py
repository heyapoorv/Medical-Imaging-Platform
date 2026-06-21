"""
Vision Transformer ViT-B/16 brain tumour classifier.

Loads ViT-B/16 pretrained on ImageNet-21k (fine-tuned on ImageNet-1K),
replaces the ``heads.head`` linear layer for ``num_classes`` outputs.

ViT-B/16 requires 224×224 inputs (16×16 patches → 196 tokens + 1 CLS token).
The YAML config for this model sets ``image_size: 224``.

Notes
-----
* ViT does not have spatial feature maps, so Grad-CAM is applied to the last
  attention block's output using the CLS token as the target.  The
  ``get_target_layer`` method returns the last encoder block so that
  third-party Grad-CAM libraries (e.g. ``pytorch-grad-cam``) can handle it
  via ``GradCAMPlusPlus`` with a custom ``reshape_transform``.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor
from torchvision import models
from torchvision.models import ViT_B_16_Weights

from models.base import BrainTumorClassifier


class ViTB16Classifier(BrainTumorClassifier):
    """
    Vision Transformer ViT-B/16 fine-tuned for brain tumour classification.

    Parameters
    ----------
    num_classes:
        Number of output classes (default: 4).
    pretrained:
        Load ImageNet-1K weights when ``True``.
    dropout_rate:
        Not directly used by ViT (it has its own attention dropout), but kept
        for API consistency.  We insert a Dropout before the final Linear.
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        dropout_rate: float = 0.1,
    ) -> None:
        super().__init__(num_classes=num_classes, model_name="vit_b16")

        weights  = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.vit_b_16(weights=weights)

        # Replace the classification head
        # backbone.heads is an nn.Sequential with a single Linear("head")
        in_features: int = backbone.heads.head.in_features  # 768 for ViT-B
        backbone.heads = nn.Sequential(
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
        Return the last transformer encoder block.

        For Grad-CAM on ViT, use a library-specific ``reshape_transform`` that
        reshapes the (N, 197, 768) token sequence into a spatial map, then
        drops the CLS token to produce (N, 768, 14, 14).
        """
        return self.backbone.encoder.layers[-1]

    def freeze_backbone(self, freeze: bool = True) -> None:
        """
        Freeze or unfreeze all backbone parameters except the final head.

        A common two-phase strategy for ViT:
        1. Freeze all → train only the head for a few epochs.
        2. Unfreeze → fine-tune the last few encoder layers end-to-end.
        """
        for name, param in self.backbone.named_parameters():
            if not name.startswith("heads"):
                param.requires_grad = not freeze
