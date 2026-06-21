"""
Model evaluation: metrics computation and report generation.

``Evaluator`` runs the model over the test set, collects predictions, and
computes accuracy, per-class precision/recall/F1, ROC-AUC, and a confusion
matrix using ``sklearn.metrics``.  Results are saved to a JSON file and the
numpy confusion matrix is returned for downstream plotting.

The ``evaluate()`` method now accepts an optional ``model_meta`` dict so that
model-level metadata (parameter counts, size_mb, benchmark results) can be
embedded directly into the JSON report for the multi-model comparison pipeline.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from models.base import BrainTumorClassifier

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Evaluate a trained ``BrainTumorClassifier`` on a held-out test set.

    Parameters
    ----------
    model:
        The model to evaluate (should be loaded with best-checkpoint weights).
    device:
        ``torch.device`` to run inference on.
    class_names:
        Ordered list of class name strings.
    """

    def __init__(
        self,
        model: BrainTumorClassifier,
        device: torch.device,
        class_names: List[str],
    ) -> None:
        self.model       = model
        self.device      = device
        self.class_names = class_names

    # ── Inference ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _collect_predictions(
        self, loader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Run inference over all batches and collect ground-truth labels,
        hard predictions, softmax probabilities, and source file paths.

        Returns
        -------
        y_true  : np.ndarray of shape (N,)
        y_pred  : np.ndarray of shape (N,)
        y_proba : np.ndarray of shape (N, num_classes)  – softmax probabilities
        paths   : list of N source image path strings
        """
        self.model.eval()
        self.model.to(self.device)

        all_true:  List[int]       = []
        all_pred:  List[int]       = []
        all_proba: List[List[float]] = []
        all_paths: List[str]       = []

        for images, labels, paths in loader:
            images = images.to(self.device, non_blocking=True)
            logits = self.model(images)
            proba  = torch.softmax(logits, dim=1).cpu().numpy()
            preds  = logits.argmax(dim=1).cpu().numpy().tolist()

            all_true.extend(labels.numpy().tolist())
            all_pred.extend(preds)
            all_proba.extend(proba.tolist())
            all_paths.extend(list(paths))

        return (
            np.array(all_true,  dtype=np.int64),
            np.array(all_pred,  dtype=np.int64),
            np.array(all_proba, dtype=np.float32),
            all_paths,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def evaluate(
        self,
        test_loader: DataLoader,
        report_path: Path,
        model_meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        """
        Compute all metrics and save the JSON report.

        Parameters
        ----------
        test_loader:
            DataLoader for the held-out test set.
        report_path:
            Path where ``metrics.json`` is written.

        Returns
        -------
        metrics : dict
            Full metrics dictionary (also written to disk as JSON).
        cm : np.ndarray
            Integer confusion matrix of shape ``(num_classes, num_classes)``.
        """
        logger.info("Running evaluation on test set (%d batches)...", len(test_loader))
        y_true, y_pred, y_proba, paths = self._collect_predictions(test_loader)

        # ── Scalar metrics ────────────────────────────────────────────────────
        accuracy = float(accuracy_score(y_true, y_pred))

        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, labels=list(range(len(self.class_names)))
        )
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        weighted_f1 = float(
            precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[2]
        )

        # ── ROC-AUC (macro one-vs-rest) ───────────────────────────────────────
        try:
            roc_auc = float(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
            )
        except ValueError:
            # Falls back gracefully when only one class is present in y_true
            roc_auc = float("nan")

        # ── Confusion matrix ──────────────────────────────────────────────────
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(self.class_names))))

        # ── Per-class metrics ─────────────────────────────────────────────────
        per_class: Dict[str, Dict[str, float]] = {}
        for idx, cls_name in enumerate(self.class_names):
            per_class[cls_name] = {
                "precision": float(precision[idx]),
                "recall":    float(recall[idx]),
                "f1":        float(f1[idx]),
                "support":   int(support[idx]),
            }

        # ── Full report dict ──────────────────────────────────────────────────
        metrics: Dict[str, Any] = {
            "overall": {
                "accuracy":          accuracy,
                "macro_precision":   float(macro_precision),
                "macro_recall":      float(macro_recall),
                "macro_f1":          float(macro_f1),
                "weighted_f1":       weighted_f1,
                "roc_auc":           roc_auc,
                "n_test_samples":    int(len(y_true)),
            },
            "per_class":         per_class,
            "confusion_matrix":  cm.tolist(),
            "class_names":       self.class_names,
        }

        # Embed model-level metadata if provided
        if model_meta is not None:
            metrics["model_meta"] = model_meta

        # ── Console summary ───────────────────────────────────────────────────
        logger.info("── Test Set Evaluation ──────────────────────────────")
        logger.info("  Accuracy     : %.4f", accuracy)
        logger.info("  Macro F1     : %.4f", macro_f1)
        logger.info("  Weighted F1  : %.4f", weighted_f1)
        logger.info("  ROC-AUC (M)  : %.4f", roc_auc)
        for cls_name, m in per_class.items():
            logger.info(
                "  %-15s → P=%.3f  R=%.3f  F1=%.3f  (n=%d)",
                cls_name,
                m["precision"],
                m["recall"],
                m["f1"],
                m["support"],
            )
        logger.info("─────────────────────────────────────────────────────")

        # ── Write JSON ────────────────────────────────────────────────────────
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        logger.info("Metrics saved → %s", report_path)

        return metrics, cm
