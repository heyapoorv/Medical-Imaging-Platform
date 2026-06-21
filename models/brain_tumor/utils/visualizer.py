"""
Training and comparison visualisation utilities.

Generates publication-quality matplotlib figures and saves them to disk.
All functions accept explicit output paths so they integrate cleanly with the
config-driven output directory layout.

Single-model plots
------------------
* :func:`plot_training_curves` – loss and accuracy curves over epochs.
* :func:`plot_confusion_matrix` – normalised heatmap.

Multi-model comparison plots
----------------------------
* :func:`plot_accuracy_comparison` – horizontal bar chart of test accuracy.
* :func:`plot_f1_comparison`       – horizontal bar chart of macro-F1.
* :func:`plot_latency_comparison`  – dual-axis bar chart of latency + model size.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend – safe on headless servers
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import seaborn as sns


# ── Palette ──────────────────────────────────────────────────────────────────

_TRAIN_COLOUR = "#4C9BE8"
_VAL_COLOUR   = "#F28C38"
_ACC_COLOUR   = "#56C596"


# ── Public functions ─────────────────────────────────────────────────────────

def plot_training_curves(
    history: Dict[str, List[float]],
    output_path: Path,
    title: str = "Training Curves – ResNet50",
) -> None:
    """
    Plot training & validation loss alongside validation accuracy.

    Parameters
    ----------
    history:
        Dictionary with keys ``"train_loss"``, ``"val_loss"``, and
        ``"val_acc"`` – each mapping to a list of per-epoch float values.
    output_path:
        Absolute path where the PNG figure is saved.
    title:
        Figure suptitle.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)

    # ── Loss panel ───────────────────────────────────────────────────────────
    ax1.plot(epochs, history["train_loss"], color=_TRAIN_COLOUR,
             lw=2, marker="o", markersize=3, label="Train Loss")
    ax1.plot(epochs, history["val_loss"], color=_VAL_COLOUR,
             lw=2, marker="s", markersize=3, linestyle="--", label="Val Loss")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax1.set_title("Loss", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Annotate best val loss
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    best_val   = min(history["val_loss"])
    ax1.axvline(best_epoch, color=_VAL_COLOUR, linestyle=":", alpha=0.6)
    ax1.annotate(
        f"Best\n{best_val:.4f}",
        xy=(best_epoch, best_val),
        xytext=(best_epoch + 0.5, best_val + 0.02),
        fontsize=8,
        color=_VAL_COLOUR,
        arrowprops={"arrowstyle": "->", "color": _VAL_COLOUR},
    )

    # ── Accuracy panel ───────────────────────────────────────────────────────
    ax2.plot(epochs, history["val_acc"], color=_ACC_COLOUR,
             lw=2, marker="^", markersize=3, label="Val Accuracy")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy", fontsize=11)
    ax2.set_title("Validation Accuracy", fontsize=12, fontweight="bold")
    ax2.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    best_acc_epoch = int(np.argmax(history["val_acc"])) + 1
    best_acc       = max(history["val_acc"])
    ax2.axvline(best_acc_epoch, color=_ACC_COLOUR, linestyle=":", alpha=0.6)
    ax2.annotate(
        f"Best\n{best_acc:.2%}",
        xy=(best_acc_epoch, best_acc),
        xytext=(best_acc_epoch + 0.5, best_acc - 0.07),
        fontsize=8,
        color=_ACC_COLOUR,
        arrowprops={"arrowstyle": "->", "color": _ACC_COLOUR},
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    output_path: Path,
    title: str = "Confusion Matrix – ResNet50",
    normalize: bool = True,
) -> None:
    """
    Plot and save a styled confusion matrix heatmap.

    Parameters
    ----------
    cm:
        2-D integer numpy array of shape ``(num_classes, num_classes)``.
    class_names:
        Ordered list of class label strings (same order as the matrix axes).
    output_path:
        Absolute path where the PNG figure is saved.
    title:
        Figure title.
    normalize:
        When ``True``, display row-normalised (recall) values alongside raw
        counts.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(class_names)

    if normalize:
        row_sums   = cm.sum(axis=1, keepdims=True).clip(min=1)
        cm_norm    = cm.astype(float) / row_sums
        annot_data = np.empty_like(cm, dtype=object)
        for i in range(n):
            for j in range(n):
                annot_data[i, j] = f"{cm_norm[i, j]:.2f}\n({cm[i, j]})"
        heat_data = cm_norm
    else:
        annot_data = cm
        heat_data  = cm.astype(float)

    fig, ax = plt.subplots(figsize=(max(6, n * 1.8), max(5, n * 1.6)))

    sns.heatmap(
        heat_data,
        annot=annot_data,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Normalised Recall" if normalize else "Count"},
        ax=ax,
    )

    ax.set_xlabel("Predicted Label", fontsize=12, labelpad=10)
    ax.set_ylabel("True Label", fontsize=12, labelpad=10)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=15)
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Multi-model comparison charts ─────────────────────────────────────────────

_MODEL_PALETTE = [
    "#4C9BE8", "#F28C38", "#56C596", "#E8668C", "#A78BFA",
    "#34D399", "#FB923C", "#60A5FA", "#F472B6", "#94A3B8",
]


def _horizontal_bar_chart(
    model_names: list[str],
    values:      list[float],
    output_path: Path,
    title:       str,
    xlabel:      str,
    xlim:        tuple[float, float] = (0.0, 1.0),
    fmt:         str = ".4f",
    vline:       float | None = None,
) -> None:
    """Internal helper that draws a styled horizontal bar chart."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n      = len(model_names)
    colours = [_MODEL_PALETTE[i % len(_MODEL_PALETTE)] for i in range(n)]
    y_pos   = list(range(n))

    fig, ax = plt.subplots(figsize=(10, max(3, n * 0.9)))

    bars = ax.barh(y_pos, values, color=colours, edgecolor="white",
                   linewidth=0.8, height=0.6)

    # Value labels
    for bar, val in zip(bars, values):
        lbl = f"{val:{fmt}}" if not (val != val) else "N/A"  # NaN guard
        ax.text(
            bar.get_width() + (xlim[1] - xlim[0]) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            lbl,
            va="center",
            fontsize=9,
            color="#333333",
        )

    # Optional vertical reference line
    if vline is not None:
        ax.axvline(vline, color="#666666", linestyle="--", lw=1.2, alpha=0.7,
                   label=f"Ref = {vline:{fmt}}")
        ax.legend(fontsize=9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(model_names, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(xlim[0], xlim[1] + (xlim[1] - xlim[0]) * 0.12)
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.invert_yaxis()  # Best model on top

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_comparison(
    model_names: list[str],
    accuracies:  list[float],
    output_path: Path,
    title:       str = "Test Accuracy Comparison",
) -> None:
    """
    Horizontal bar chart comparing test accuracy across models.

    Parameters
    ----------
    model_names:
        List of model name strings (one per bar).
    accuracies:
        Corresponding accuracy values in ``[0, 1]``.
    output_path:
        Absolute path where the PNG is saved.
    title:
        Figure title.
    """
    best = max((v for v in accuracies if v == v), default=None)  # NaN-safe
    _horizontal_bar_chart(
        model_names=model_names,
        values=accuracies,
        output_path=output_path,
        title=title,
        xlabel="Accuracy",
        xlim=(max(0.0, min(v for v in accuracies if v == v) - 0.05), 1.0),
        fmt=".4f",
        vline=best,
    )


def plot_f1_comparison(
    model_names: list[str],
    f1_scores:   list[float],
    output_path: Path,
    title:       str = "Macro-F1 Score Comparison",
) -> None:
    """
    Horizontal bar chart comparing macro-F1 scores across models.

    Parameters
    ----------
    model_names:
        List of model name strings.
    f1_scores:
        Corresponding macro-F1 values in ``[0, 1]``.
    output_path:
        Absolute path where the PNG is saved.
    title:
        Figure title.
    """
    best = max((v for v in f1_scores if v == v), default=None)
    _horizontal_bar_chart(
        model_names=model_names,
        values=f1_scores,
        output_path=output_path,
        title=title,
        xlabel="Macro F1 Score",
        xlim=(max(0.0, min(v for v in f1_scores if v == v) - 0.05), 1.0),
        fmt=".4f",
        vline=best,
    )


def plot_latency_comparison(
    model_names: list[str],
    latencies:   list[float],
    sizes_mb:    list[float],
    output_path: Path,
    title:       str = "Inference Latency & Model Size Comparison",
) -> None:
    """
    Dual-axis horizontal bar chart: single-image latency (ms) + model size (MB).

    Parameters
    ----------
    model_names:
        List of model name strings.
    latencies:
        Single-image latency values in milliseconds.
    sizes_mb:
        Model sizes in megabytes (parameter memory).
    output_path:
        Absolute path where the PNG is saved.
    title:
        Figure title.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n     = len(model_names)
    y_pos = np.arange(n)
    bar_h = 0.35
    colours_lat  = "#4C9BE8"
    colours_size = "#F28C38"

    fig, ax1 = plt.subplots(figsize=(12, max(3, n * 1.0)))
    ax2 = ax1.twiny()  # Second x-axis on top for model size

    # Latency bars (bottom x-axis)
    bars1 = ax1.barh(
        y_pos + bar_h / 2, latencies, height=bar_h,
        color=colours_lat, label="Latency (ms)", edgecolor="white",
    )
    # Model size bars (top x-axis)
    bars2 = ax2.barh(
        y_pos - bar_h / 2, sizes_mb, height=bar_h,
        color=colours_size, label="Size (MB)", edgecolor="white", alpha=0.85,
    )

    # Value labels – latency
    for bar, val in zip(bars1, latencies):
        if val == val:  # NaN guard
            ax1.text(bar.get_width() * 1.02, bar.get_y() + bar.get_height() / 2,
                     f"{val:.2f} ms", va="center", fontsize=8, color="#333333")

    # Value labels – size
    for bar, val in zip(bars2, sizes_mb):
        if val == val:
            ax2.text(bar.get_width() * 1.02, bar.get_y() + bar.get_height() / 2,
                     f"{val:.1f} MB", va="center", fontsize=8, color="#8B4513")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(model_names, fontsize=10)
    ax1.set_xlabel("Latency per image (ms)", fontsize=11, color=colours_lat)
    ax2.set_xlabel("Model size (MB)",         fontsize=11, color=colours_size)
    ax1.tick_params(axis="x", colors=colours_lat)
    ax2.tick_params(axis="x", colors=colours_size)

    ax1.set_title(title, fontsize=13, fontweight="bold", pad=30)
    ax1.grid(axis="x", alpha=0.25)
    ax1.spines[["top"]].set_visible(False)
    ax1.invert_yaxis()

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9,
               loc="lower right")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
