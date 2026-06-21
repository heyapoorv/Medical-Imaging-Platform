"""
DataLoader factory.

Splits the training directory into train/val subsets and wires up all three
loaders (train, val, test) with correct transforms, seeded workers, and
optional class-weighted sampling to handle imbalanced datasets.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from data.dataset import BrainTumorDataset
from data.transforms import get_train_transforms, get_val_transforms
from utils.seed import worker_init_fn

logger = logging.getLogger(__name__)


def _class_weights_for_sampler(
    dataset: BrainTumorDataset,
    indices: List[int],
) -> List[float]:
    """
    Compute per-sample weights for ``WeightedRandomSampler``.

    Each sample weight is the inverse of its class frequency so that every
    class is drawn equally often during training.

    Reads labels directly from ``dataset._samples`` (metadata only) – does
    **not** open or decode any image files, making this O(n) in time and O(1)
    in disk I/O regardless of dataset size.
    """
    # Access (path, label) tuples directly – no image decoding
    labels = [dataset._samples[i][1] for i in indices]
    class_counts = torch.zeros(dataset.num_classes)
    for lbl in labels:
        class_counts[lbl] += 1
    class_weights  = 1.0 / class_counts.clamp(min=1)
    sample_weights = [float(class_weights[lbl]) for lbl in labels]
    return sample_weights


def build_dataloaders(
    cfg: Any,
    use_weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """
    Build train, validation, and test ``DataLoader`` instances.

    The train/val split is performed on ``cfg.data.dataset_root``; the test
    loader reads from ``cfg.data.test_dir``.  A fixed seed-based random split
    ensures the same partition across runs.

    Parameters
    ----------
    cfg:
        Parsed configuration object.
    use_weighted_sampler:
        When ``True``, use ``WeightedRandomSampler`` for the training loader
        to counteract class imbalance.

    Returns
    -------
    train_loader, val_loader, test_loader, class_names
    """
    train_transforms = get_train_transforms(cfg)
    val_transforms   = get_val_transforms(cfg)

    # ── Full training dataset (before split) ─────────────────────────────────
    full_train_ds = BrainTumorDataset(
        root_dir=Path(cfg.data.dataset_root),
        transform=train_transforms,
    )
    class_names = full_train_ds.class_names

    # Deterministic train/val split
    n_total = len(full_train_ds)
    n_val   = max(1, math.floor(n_total * cfg.data.val_split))
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(cfg.training.seed)
    train_idx, val_idx = torch.utils.data.random_split(
        range(n_total), [n_train, n_val], generator=generator
    )
    train_indices = list(train_idx)
    val_indices   = list(val_idx)

    # Validation subset uses val transforms (no augmentation)
    val_ds_raw = BrainTumorDataset(
        root_dir=Path(cfg.data.dataset_root),
        transform=val_transforms,
    )

    train_subset = Subset(full_train_ds, train_indices)
    val_subset   = Subset(val_ds_raw,    val_indices)

    logger.info(
        "Split: %d train / %d val  (val_split=%.2f)",
        len(train_subset),
        len(val_subset),
        cfg.data.val_split,
    )

    # ── Sampler ──────────────────────────────────────────────────────────────
    train_sampler = None
    shuffle       = True

    if use_weighted_sampler:
        weights      = _class_weights_for_sampler(full_train_ds, train_indices)
        train_sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True,
            generator=torch.Generator().manual_seed(cfg.training.seed),
        )
        shuffle = False  # Sampler and shuffle are mutually exclusive

    # ── Loaders ──────────────────────────────────────────────────────────────
    # On Windows, multiprocessing DataLoader workers use the 'spawn' start
    # method which has significant overhead. Fall back to num_workers=0
    # (in-process loading) automatically if running on Windows, unless the
    # config explicitly requests workers.
    num_workers = cfg.data.num_workers
    if sys.platform == "win32" and num_workers > 0:
        logger.debug(
            "Windows detected: overriding num_workers=%d → 0 to avoid spawn "
            "overhead. Set data.num_workers: 0 in your config to silence this.",
            num_workers,
        )
        num_workers = 0

    common_kwargs: Dict[str, Any] = {
        "batch_size":         cfg.data.batch_size,
        "num_workers":        num_workers,
        "pin_memory":         cfg.data.pin_memory and num_workers > 0,
        "worker_init_fn":     worker_init_fn if num_workers > 0 else None,
        "persistent_workers": num_workers > 0,
        "drop_last":          False,
    }

    train_loader = DataLoader(
        train_subset,
        sampler=train_sampler,
        shuffle=shuffle if train_sampler is None else False,
        **common_kwargs,
    )
    val_loader = DataLoader(val_subset, shuffle=False, **common_kwargs)

    # ── Test loader ──────────────────────────────────────────────────────────
    test_ds = BrainTumorDataset(
        root_dir=Path(cfg.data.test_dir),
        transform=val_transforms,
    )
    test_loader = DataLoader(test_ds, shuffle=False, **common_kwargs)

    logger.info("Test set: %d samples", len(test_ds))
    return train_loader, val_loader, test_loader, class_names
