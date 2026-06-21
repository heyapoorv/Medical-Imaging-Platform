"""
Brain Tumor MRI Dataset.

Implements a ``torch.utils.data.Dataset`` that auto-discovers class folders
from a root directory, applies configurable transforms, and returns
``(image_tensor, class_index, image_path)`` tuples.  The path is included so
that Grad-CAM and error-analysis tools can trace predictions back to source
files without carrying a separate index.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class BrainTumorDataset(Dataset):
    """
    Dataset for brain-tumour MRI classification.

    Folder structure expected::

        root/
            glioma/
                img001.jpg
                img002.jpg
                ...
            meningioma/
                ...
            no_tumor/
                ...
            pituitary/
                ...

    Class names and indices are derived **automatically** from the sorted list
    of sub-directory names so no manual label mapping is required.

    Parameters
    ----------
    root_dir:
        Path to the dataset root directory.
    transform:
        Optional callable applied to each ``PIL.Image`` before returning.
    subset_fraction:
        When ``< 1.0``, use only this fraction of samples (useful for fast
        smoke-tests).  Samples are selected deterministically by index to
        ensure reproducibility across runs.
    """

    def __init__(
        self,
        root_dir: Path | str,
        transform: Optional[Callable] = None,
        subset_fraction: float = 1.0,
    ) -> None:
        self.root_dir   = Path(root_dir)
        self.transform  = transform

        if not self.root_dir.exists():
            raise FileNotFoundError(
                f"Dataset root not found: {self.root_dir}"
            )

        # Auto-discover sorted class folders
        self._class_names: List[str] = sorted(
            d.name
            for d in self.root_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )
        if not self._class_names:
            raise ValueError(
                f"No class sub-directories found under {self.root_dir}"
            )

        self._class_to_idx: Dict[str, int] = {
            cls: idx for idx, cls in enumerate(self._class_names)
        }

        # Collect (path, label) pairs
        self._samples: List[Tuple[Path, int]] = []
        for cls_name in self._class_names:
            cls_dir = self.root_dir / cls_name
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}:
                    self._samples.append((img_path, self._class_to_idx[cls_name]))

        if not self._samples:
            raise ValueError(
                f"No image files found under {self.root_dir}. "
                "Supported extensions: jpg, jpeg, png, bmp, tiff."
            )

        # Optional subset (deterministic)
        if subset_fraction < 1.0:
            n = max(1, int(len(self._samples) * subset_fraction))
            step = max(1, len(self._samples) // n)
            self._samples = self._samples[::step][:n]

        # Log class distribution
        from collections import Counter
        dist = Counter(label for _, label in self._samples)
        logger.info(
            "Dataset loaded from '%s': %d samples, %d classes",
            self.root_dir,
            len(self._samples),
            len(self._class_names),
        )
        for cls_name, idx in self._class_to_idx.items():
            logger.debug("  %-20s → class %d  (%d samples)", cls_name, idx, dist[idx])

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def class_names(self) -> List[str]:
        """Ordered list of class name strings."""
        return self._class_names

    @property
    def class_to_idx(self) -> Dict[str, int]:
        """Mapping from class name to integer label."""
        return self._class_to_idx

    @property
    def num_classes(self) -> int:
        """Number of distinct classes."""
        return len(self._class_names)

    # ── Dataset interface ────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> Tuple[Tensor, int, str]:
        """
        Return ``(image_tensor, label, path_str)`` for the given index.

        Parameters
        ----------
        index:
            Sample index.

        Returns
        -------
        image_tensor:
            Float tensor of shape ``(C, H, W)`` after transforms.
        label:
            Integer class index.
        path_str:
            Absolute path of the source image file (as a string).
        """
        img_path, label = self._samples[index]

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load image '{img_path}': {exc}"
            ) from exc

        if self.transform is not None:
            image = self.transform(image)

        return image, label, str(img_path)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"root='{self.root_dir}', "
            f"classes={self._class_names}, "
            f"n_samples={len(self._samples)})"
        )
