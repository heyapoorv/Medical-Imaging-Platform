"""
Model factory.

A single ``build_model`` entry-point selects and instantiates the correct
``BrainTumorClassifier`` subclass based on the ``cfg.model.name`` string.
Adding a new architecture requires only:

1. Implementing a new subclass of :class:`models.base.BrainTumorClassifier`.
2. Adding one entry to the ``_REGISTRY`` dict below.

All imports are done lazily inside the kwargs factories so that GPU memory and
model weights are never loaded for architectures that are not requested.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Type

from models.base import BrainTumorClassifier

logger = logging.getLogger(__name__)


# ── Per-model kwargs factories ────────────────────────────────────────────────
# Each factory receives the full parsed config and returns constructor kwargs.
# Keep these thin – heavyweight imports happen inside the factory so unused
# model weights are never downloaded.

def _resnet50_kwargs(cfg: Any) -> Dict[str, Any]:
    from models.resnet50 import ResNet50Classifier  # noqa: F401 (side-effect import)
    return {"num_classes": cfg.model.num_classes, "pretrained": cfg.model.pretrained}


def _densenet121_kwargs(cfg: Any) -> Dict[str, Any]:
    from models.densenet121 import DenseNet121Classifier  # noqa: F401
    return {"num_classes": cfg.model.num_classes, "pretrained": cfg.model.pretrained}


def _efficientnet_b3_kwargs(cfg: Any) -> Dict[str, Any]:
    from models.efficientnet_b3 import EfficientNetB3Classifier  # noqa: F401
    return {"num_classes": cfg.model.num_classes, "pretrained": cfg.model.pretrained}


def _vit_b16_kwargs(cfg: Any) -> Dict[str, Any]:
    from models.vit import ViTB16Classifier  # noqa: F401
    return {"num_classes": cfg.model.num_classes, "pretrained": cfg.model.pretrained}


def _swin_t_kwargs(cfg: Any) -> Dict[str, Any]:
    from models.swin import SwinTClassifier  # noqa: F401
    return {"num_classes": cfg.model.num_classes, "pretrained": cfg.model.pretrained}


# ── Registry ─────────────────────────────────────────────────────────────────
# Maps lowercase config name → (ClassLoader, kwargs_factory).
# ClassLoader is a callable that returns the concrete class (deferred import).

def _cls(module: str, name: str) -> Callable[[], Type[BrainTumorClassifier]]:
    """Return a zero-arg factory that imports and returns a class on demand."""
    def _load() -> Type[BrainTumorClassifier]:
        import importlib
        mod = importlib.import_module(module)
        return getattr(mod, name)
    return _load


_REGISTRY: Dict[
    str,
    tuple[Callable[[], Type[BrainTumorClassifier]], Callable[[Any], Dict[str, Any]]],
] = {
    "resnet50":        (_cls("models.resnet50",        "ResNet50Classifier"),     _resnet50_kwargs),
    "densenet121":     (_cls("models.densenet121",     "DenseNet121Classifier"),  _densenet121_kwargs),
    "efficientnet_b3": (_cls("models.efficientnet_b3", "EfficientNetB3Classifier"), _efficientnet_b3_kwargs),
    "vit_b16":         (_cls("models.vit",             "ViTB16Classifier"),       _vit_b16_kwargs),
    "swin_t":          (_cls("models.swin",            "SwinTClassifier"),        _swin_t_kwargs),
}


# ── Public API ────────────────────────────────────────────────────────────────

def build_model(cfg: Any) -> BrainTumorClassifier:
    """
    Instantiate and return the model specified in *cfg*.

    Parameters
    ----------
    cfg:
        Parsed configuration object.  Required fields:

        * ``cfg.model.name``        – registry key (case-insensitive)
        * ``cfg.model.num_classes`` – integer number of output classes
        * ``cfg.model.pretrained``  – bool, whether to use ImageNet weights

    Returns
    -------
    BrainTumorClassifier
        Concrete model instance ready for ``.to(device)`` and training.

    Raises
    ------
    ValueError
        If ``cfg.model.name`` is not a registered architecture.
    """
    model_name = cfg.model.name.lower()

    if model_name not in _REGISTRY:
        available = list(_REGISTRY.keys())
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {available}"
        )

    cls_loader, kwargs_fn = _REGISTRY[model_name]
    cls    = cls_loader()
    kwargs = kwargs_fn(cfg)
    model  = cls(**kwargs)

    info = model.get_model_info()
    logger.info(
        "Model built: %-18s | classes=%d | params=%s (trainable=%s) | size=%.1f MB",
        info["model_name"],
        info["num_classes"],
        f"{info['total']:,}",
        f"{info['trainable']:,}",
        info["model_size_mb"],
    )
    return model


def list_available_models() -> list[str]:
    """Return the names of all registered model architectures."""
    return list(_REGISTRY.keys())
