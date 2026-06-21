"""
Multi-model comparison report generator.

``ModelComparator`` aggregates per-model ``metrics.json`` files (produced by
``Evaluator``) together with benchmark results (produced by
``Benchmarker``) and generates:

* ``outputs/reports/model_comparison.csv`` – flat CSV with one row per model
* ``outputs/plots/accuracy_comparison.png``
* ``outputs/plots/f1_comparison.png``
* ``outputs/plots/latency_comparison.png``

Usage example::

    from evaluation.comparator import ModelComparator

    cmp = ModelComparator(reports_dir=Path("outputs/reports"),
                          plots_dir=Path("outputs/plots"))

    cmp.add_result(model_name="resnet50",   metrics=metrics_dict, benchmark=bench_dict, model_info=info_dict)
    cmp.add_result(model_name="densenet121", ...)
    ...

    cmp.save_csv()
    cmp.save_plots()
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from utils.visualizer import (
    plot_accuracy_comparison,
    plot_f1_comparison,
    plot_latency_comparison,
)

logger = logging.getLogger(__name__)


# ── Row schema ────────────────────────────────────────────────────────────────
# These are the columns written to model_comparison.csv (in order).

_CSV_COLUMNS = [
    "model_name",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "parameters",
    "trainable_parameters",
    "model_size_mb",
    "latency_ms",
    "batch_latency_ms",
    "fps",
    "device",
]


class ModelComparator:
    """
    Accumulates per-model evaluation results and writes comparison artifacts.

    Parameters
    ----------
    reports_dir:
        Directory where ``model_comparison.csv`` is saved.
    plots_dir:
        Directory where the three comparison PNG charts are saved.
    """

    def __init__(self, reports_dir: Path, plots_dir: Path) -> None:
        self.reports_dir = Path(reports_dir)
        self.plots_dir   = Path(plots_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        self._rows: List[Dict[str, Any]] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def add_result(
        self,
        model_name:  str,
        metrics:     Dict[str, Any],
        benchmark:   Optional[Dict[str, Any]] = None,
        model_info:  Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Register one model's evaluation result.

        Parameters
        ----------
        model_name:
            Human-readable model identifier (e.g. ``"resnet50"``).
        metrics:
            Dict returned by ``Evaluator.evaluate()`` – must contain the
            ``"overall"`` key with sub-keys ``accuracy``, ``macro_precision``,
            ``macro_recall``, ``macro_f1``, ``roc_auc``.
        benchmark:
            Optional dict returned by ``benchmark_inference()`` – keys:
            ``latency_ms``, ``batch_latency_ms``, ``fps``, ``device``.
        model_info:
            Optional dict returned by ``model.get_model_info()`` – keys:
            ``total``, ``trainable``, ``model_size_mb``.
        """
        overall = metrics.get("overall", {})
        bench   = benchmark   or {}
        info    = model_info  or {}

        row: Dict[str, Any] = {
            "model_name":           model_name,
            "accuracy":             overall.get("accuracy",        float("nan")),
            "precision":            overall.get("macro_precision", float("nan")),
            "recall":               overall.get("macro_recall",    float("nan")),
            "f1":                   overall.get("macro_f1",        float("nan")),
            "roc_auc":              overall.get("roc_auc",         float("nan")),
            "parameters":           info.get("total",              0),
            "trainable_parameters": info.get("trainable",          0),
            "model_size_mb":        info.get("model_size_mb",      float("nan")),
            "latency_ms":           bench.get("latency_ms",        float("nan")),
            "batch_latency_ms":     bench.get("batch_latency_ms",  float("nan")),
            "fps":                  bench.get("fps",               float("nan")),
            "device":               bench.get("device",            ""),
        }
        self._rows.append(row)
        logger.debug("Comparator: added row for '%s'", model_name)

    def save_csv(self, filename: str = "model_comparison.csv") -> Path:
        """
        Write the accumulated rows to a CSV file.

        Parameters
        ----------
        filename:
            Output filename relative to ``self.reports_dir``.

        Returns
        -------
        Path
            Absolute path of the written CSV file.
        """
        out_path = self.reports_dir / filename
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for row in self._rows:
                writer.writerow(row)
        logger.info("Comparison CSV saved → %s", out_path)
        return out_path

    def save_plots(self) -> Dict[str, Path]:
        """
        Generate and save the three comparison bar charts.

        Returns
        -------
        dict
            Mapping ``"accuracy"`` / ``"f1"`` / ``"latency"`` → saved ``Path``.
        """
        if not self._rows:
            logger.warning("ModelComparator: no rows – skipping plots.")
            return {}

        model_names  = [r["model_name"]  for r in self._rows]
        accuracies   = [r["accuracy"]    for r in self._rows]
        f1_scores    = [r["f1"]          for r in self._rows]
        latencies    = [r["latency_ms"]  for r in self._rows]
        sizes_mb     = [r["model_size_mb"] for r in self._rows]

        paths: Dict[str, Path] = {}

        acc_path = self.plots_dir / "accuracy_comparison.png"
        plot_accuracy_comparison(model_names, accuracies, acc_path)
        paths["accuracy"] = acc_path

        f1_path = self.plots_dir / "f1_comparison.png"
        plot_f1_comparison(model_names, f1_scores, f1_path)
        paths["f1"] = f1_path

        lat_path = self.plots_dir / "latency_comparison.png"
        plot_latency_comparison(model_names, latencies, sizes_mb, lat_path)
        paths["latency"] = lat_path

        logger.info("Comparison plots saved → %s", self.plots_dir)
        return paths

    def summary(self) -> str:
        """Return a formatted ASCII table summarising all registered models."""
        if not self._rows:
            return "(no models registered)"

        header = (
            f"{'Model':<20} {'Acc':>7} {'F1':>7} {'ROC-AUC':>9} "
            f"{'Lat(ms)':>9} {'Size(MB)':>9} {'Params':>12}"
        )
        sep = "-" * len(header)
        lines = [sep, header, sep]
        for r in self._rows:
            lines.append(
                f"{r['model_name']:<20} "
                f"{r['accuracy']:>7.4f} "
                f"{r['f1']:>7.4f} "
                f"{r['roc_auc']:>9.4f} "
                f"{r['latency_ms']:>9.2f} "
                f"{r['model_size_mb']:>9.1f} "
                f"{r['parameters']:>12,}"
            )
        lines.append(sep)
        return "\n".join(lines)
