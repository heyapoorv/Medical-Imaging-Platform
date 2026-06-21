"""
Embedding extraction framework.

Extracts penultimate layer feature embeddings from trained brain tumor models.
These embeddings are compatible with downstream vector retrieval systems (like Qdrant).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.base import BrainTumorClassifier

logger = logging.getLogger(__name__)


def extract_embeddings(
    model: BrainTumorClassifier,
    dataloader: DataLoader,
    device: torch.device | str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Extract feature embeddings before the final classification head for all samples.

    Parameters
    ----------
    model : BrainTumorClassifier
        The model used for embedding extraction.
    dataloader : DataLoader
        DataLoader providing (image, label, path) batches.
    device : torch.device or str
        Device to run the inference on.

    Returns
    -------
    embeddings : np.ndarray
        Feature matrix of shape (N, embedding_dim).
    labels : np.ndarray
        Ground-truth label array of shape (N,).
    image_paths : list of str
        Source image file paths of length N.
    """
    device = torch.device(device) if isinstance(device, str) else device
    model.eval()
    model.to(device)

    all_embeddings = []
    all_labels = []
    all_paths = []

    logger.info("Extracting embeddings for %d batches...", len(dataloader))

    with torch.no_grad():
        for images, labels, paths in dataloader:
            images = images.to(device, non_blocking=True)
            # Extract features before the classification head
            features = model.get_embedding_features(images)
            
            all_embeddings.append(features.cpu().numpy())
            all_labels.extend(labels.numpy().tolist())
            all_paths.extend(list(paths))

    embeddings = np.concatenate(all_embeddings, axis=0)
    labels = np.array(all_labels, dtype=np.int64)

    return embeddings, labels, all_paths


def save_extracted_embeddings(
    output_dir: Path | str,
    embeddings: np.ndarray,
    labels: np.ndarray,
    image_paths: List[str],
) -> None:
    """
    Save the extracted embeddings, labels, and image paths to disk.

    Parameters
    ----------
    output_dir : Path or str
        Target directory to save the files.
    embeddings : np.ndarray
        The extracted feature matrix.
    labels : np.ndarray
        The ground-truth labels.
    image_paths : list of str
        The source image paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    emb_path = output_dir / "embeddings.npy"
    lbl_path = output_dir / "labels.npy"
    paths_path = output_dir / "image_paths.json"

    np.save(emb_path, embeddings)
    np.save(lbl_path, labels)

    with open(paths_path, "w", encoding="utf-8") as f:
        json.dump(image_paths, f, indent=2)

    logger.info("Embeddings saved: %s (shape: %s)", emb_path, embeddings.shape)
    logger.info("Labels saved: %s (shape: %s)", lbl_path, labels.shape)
    logger.info("Image paths saved: %s", paths_path)


if __name__ == "__main__":
    import argparse
    from configs.config_loader import load_config
    from data.loaders import build_dataloaders
    from utils.checkpoint import load_model_for_inference

    parser = argparse.ArgumentParser(description="Extract embeddings from a trained model checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pth")
    parser.add_argument("--config", type=str, required=True, help="Path to model config YAML")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save extracted embeddings")
    parser.add_argument("--device", type=str, default="auto", help="Device to run extraction on")
    args = parser.parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Load config and dataloaders
    cfg = load_config(args.config)
    _, _, test_loader, _ = build_dataloaders(cfg)

    # Load model
    model, ckpt = load_model_for_inference(args.checkpoint, device=device)

    # Extract
    embeddings, labels, paths = extract_embeddings(model, test_loader, device)

    # Save
    out_dir = args.output_dir or Path(cfg.output.base_dir) / "embeddings" / model.model_name
    save_extracted_embeddings(out_dir, embeddings, labels, paths)
