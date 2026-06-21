"""
Reproducibility helpers.

Sets random seeds for Python's ``random`` module, NumPy, PyTorch (CPU + CUDA),
and enables PyTorch's deterministic algorithm mode where available so that
training runs can be exactly reproduced given the same seed and hardware.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Fix all relevant random seeds for reproducible training.

    Parameters
    ----------
    seed:
        Integer seed value.  The same seed on the same hardware will produce
        identical results.
    deterministic:
        When ``True``, enable ``torch.use_deterministic_algorithms(True)``
        and set ``CUBLAS_WORKSPACE_CONFIG`` so that CUDA operations are
        deterministic.  This may incur a small performance cost.

    Notes
    -----
    Full determinism is only guaranteed when:
    * Using the same PyTorch version and hardware.
    * ``num_workers=0`` **or** ``worker_init_fn`` is set in the DataLoader
      (the loaders returned by :func:`data.loaders.build_dataloaders` handle
      this automatically).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # multi-GPU

    if deterministic:
        # Required for CUDA ≥ 10.2
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """
    DataLoader worker initialiser that seeds each worker independently.

    Pass this as ``worker_init_fn`` to ``torch.utils.data.DataLoader`` to
    ensure that data augmentation is reproducible across runs.
    """
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
