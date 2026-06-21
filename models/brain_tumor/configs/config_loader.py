"""
Configuration loader.

Loads a YAML config file and exposes it as a nested namespace (dot-access)
so that ``cfg.data.batch_size`` works throughout the codebase without
dictionary-style access.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml


class _Namespace:
    """
    Recursively converts a nested dict into a dot-access object.

    >>> ns = _Namespace({"data": {"batch_size": 32}})
    >>> ns.data.batch_size
    32
    """

    def __init__(self, data: Dict[str, Any]) -> None:
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, _Namespace(value))
            else:
                setattr(self, key, value)

    def __repr__(self) -> str:  # pragma: no cover
        attrs = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items())
        return f"{self.__class__.__name__}({attrs})"

    def to_dict(self) -> Dict[str, Any]:
        """Recursively convert back to a plain dict."""
        result: Dict[str, Any] = {}
        for key, value in self.__dict__.items():
            result[key] = value.to_dict() if isinstance(value, _Namespace) else value
        return result


def load_config(config_path: Path | str) -> _Namespace:
    """
    Load a YAML configuration file and resolve relative paths.

    All paths in ``data.*`` and ``output.*`` sections that are relative are
    resolved relative to the **project root** (the directory containing
    ``train.py``), not the current working directory.  This makes the pipeline
    CWD-independent.

    Parameters
    ----------
    config_path:
        Path to the YAML config file (e.g. ``configs/resnet50.yaml``).

    Returns
    -------
    _Namespace
        Dot-accessible configuration object.
    """
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f)

    cfg = _Namespace(raw)

    # Resolve relative data paths against the project root
    # (two levels up from configs/ → brain_tumor/)
    project_root = config_path.parent.parent

    def _resolve(val: str) -> str:
        p = Path(val)
        return str(project_root / p) if not p.is_absolute() else val

    cfg.data.dataset_root = _resolve(cfg.data.dataset_root)
    cfg.data.test_dir     = _resolve(cfg.data.test_dir)
    cfg.output.base_dir   = _resolve(cfg.output.base_dir)

    return cfg
