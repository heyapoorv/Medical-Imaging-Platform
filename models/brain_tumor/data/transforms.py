"""
Image transform factories for train, validation, and test splits.

All transforms are constructed from configuration values so that image size and
normalisation statistics are never hardcoded outside the config file.
"""

from __future__ import annotations

from typing import Any, Dict

from torchvision import transforms


# ImageNet normalisation statistics (used when pretrained=True)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)


def get_train_transforms(cfg: Any) -> transforms.Compose:
    """
    Return the augmentation + preprocessing pipeline for the training set.

    Applied transforms (in order):

    1. ``Resize`` – scale to ``(image_size, image_size)``
    2. ``RandomHorizontalFlip`` – p=0.5
    3. ``RandomRotation`` – ±15°
    4. ``RandomAffine`` – slight shear and scale
    5. ``ColorJitter`` – brightness/contrast/saturation perturbation
    6. ``ToTensor`` – PIL → float32 tensor in [0, 1]
    7. ``Normalize`` – ImageNet mean/std

    Parameters
    ----------
    cfg:
        Config object (or namespace) with a ``data`` attribute containing
        ``image_size`` (int).

    Returns
    -------
    torchvision.transforms.Compose
    """
    size = cfg.data.image_size

    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
                shear=5,
            ),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
                hue=0.02,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )


def get_val_transforms(cfg: Any) -> transforms.Compose:
    """
    Return the deterministic preprocessing pipeline for val/test sets.

    No random augmentation is applied – only resize, centre-crop, tensor
    conversion, and normalisation.

    Parameters
    ----------
    cfg:
        Config object with ``data.image_size`` (int).

    Returns
    -------
    torchvision.transforms.Compose
    """
    size = cfg.data.image_size
    # Centre-crop at 0.875 of input size (standard practice) then resize
    crop_size = int(size * 0.875)

    return transforms.Compose(
        [
            transforms.Resize((int(size * 1.143), int(size * 1.143))),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )


def get_inverse_normalize() -> transforms.Normalize:
    """
    Return a transform that reverses ImageNet normalisation.

    Useful for visualising tensors (e.g. Grad-CAM overlays).
    """
    mean = _IMAGENET_MEAN
    std  = _IMAGENET_STD
    inv_mean = tuple(-m / s for m, s in zip(mean, std))
    inv_std  = tuple(1.0 / s for s in std)
    return transforms.Normalize(mean=inv_mean, std=inv_std)
