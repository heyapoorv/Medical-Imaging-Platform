"""
Brain Tumor MRI Classification – Training Entry-Point
=====================================================

Usage::

    # Train with default config
    python train.py --config configs/resnet50.yaml

    # Dry-run (1 batch, no checkpoint saved)
    python train.py --config configs/resnet50.yaml --dry-run

    # Override epochs from command line
    python train.py --config configs/resnet50.yaml --epochs 10

    # Resume from existing checkpoint
    python train.py --config configs/resnet50.yaml --resume outputs/models/best_resnet50.pth

All outputs are written relative to the config's ``output.base_dir``:
    outputs/models/best_resnet50.pth
    outputs/reports/metrics.json
    outputs/plots/training_curves.png
    outputs/plots/confusion_matrix.png
    outputs/training.log
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

# ── Ensure project root is on sys.path ───────────────────────────────────────
# This allows running ``python train.py`` from any directory.
_PROJECT_ROOT = Path(__file__).parent.resolve()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from configs.config_loader import load_config
from data.loaders import build_dataloaders
from evaluation.evaluator import Evaluator
from models.factory import build_model
from training.trainer import Trainer
from utils.logger import get_logger
from utils.seed import set_seed
from utils.visualizer import plot_confusion_matrix, plot_training_curves


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Brain Tumor MRI Classification – PyTorch Training Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_ROOT / "configs" / "resnet50.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to a checkpoint .pth to resume training from.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override training.epochs from config.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override data.batch_size from config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run a single forward pass to verify the pipeline without full "
            "training.  Useful for smoke-testing data loading and model shapes."
        ),
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip test-set evaluation after training.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override training.seed from config.",
    )
    return parser.parse_args(argv)


# ── Device ────────────────────────────────────────────────────────────────────

def get_device(cfg_device: str) -> torch.device:
    if cfg_device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(cfg_device)
    return dev


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # ── Config ────────────────────────────────────────────────────────────────
    cfg = load_config(args.config)

    # Apply CLI overrides
    if args.epochs    is not None: cfg.training.epochs        = args.epochs
    if args.batch_size is not None: cfg.data.batch_size       = args.batch_size
    if args.seed      is not None:  cfg.training.seed         = args.seed

    # ── Logger ────────────────────────────────────────────────────────────────
    out_base  = Path(cfg.output.base_dir)
    log_file  = (out_base / cfg.logging.log_filename) if cfg.logging.log_to_file else None
    root_logger = get_logger("brain_tumor", level=cfg.logging.level, log_file=log_file)

    root_logger.info("=" * 60)
    root_logger.info("Brain Tumor MRI Classification Pipeline")
    root_logger.info("Config : %s", args.config)
    root_logger.info("=" * 60)

    # ── Reproducibility ───────────────────────────────────────────────────────
    set_seed(cfg.training.seed)
    root_logger.info("Random seed set to %d", cfg.training.seed)

    # ── Device ────────────────────────────────────────────────────────────────
    device = get_device(cfg.training.device)
    root_logger.info("Device: %s", device)
    if device.type == "cuda":
        root_logger.info(
            "GPU: %s  (memory: %.1f GB)",
            torch.cuda.get_device_name(device),
            torch.cuda.get_device_properties(device).total_memory / 1e9,
        )

    # ── Data ──────────────────────────────────────────────────────────────────
    root_logger.info("Building data loaders...")
    train_loader, val_loader, test_loader, class_names = build_dataloaders(cfg)
    root_logger.info("Classes: %s", class_names)

    # ── Model ─────────────────────────────────────────────────────────────────
    root_logger.info("Building model: %s", cfg.model.name)
    model = build_model(cfg)

    # Optionally resume from checkpoint
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        root_logger.info("Resumed from checkpoint: %s (epoch %d)", args.resume, ckpt["epoch"])

    # ── Dry-run smoke test ────────────────────────────────────────────────────
    if args.dry_run:
        model.to(device).eval()
        batch, labels, _ = next(iter(train_loader))
        with torch.no_grad():
            out = model(batch.to(device))
        root_logger.info(
            "Dry-run OK | input=%s  output=%s  classes=%d",
            tuple(batch.shape),
            tuple(out.shape),
            cfg.model.num_classes,
        )
        return

    # ── Train ─────────────────────────────────────────────────────────────────
    trainer = Trainer(
        model       = model,
        cfg         = cfg,
        device      = device,
        class_names = class_names,
    )
    history = trainer.fit(train_loader, val_loader)

    # ── Visualise training curves ─────────────────────────────────────────────
    plots_dir   = out_base / "plots"
    curves_path = plots_dir / cfg.output.curves_filename
    plot_training_curves(history, output_path=curves_path)
    root_logger.info("Training curves saved → %s", curves_path)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    if not args.no_eval:
        root_logger.info("Loading best checkpoint for evaluation...")
        trainer.load_best_checkpoint()

        evaluator = Evaluator(
            model       = trainer.model,
            device      = device,
            class_names = class_names,
        )
        report_path = out_base / "reports" / cfg.output.metrics_filename
        metrics, cm = evaluator.evaluate(test_loader, report_path=report_path)

        # Confusion matrix plot
        cm_path = plots_dir / cfg.output.confusion_matrix_filename
        plot_confusion_matrix(cm, class_names=class_names, output_path=cm_path)
        root_logger.info("Confusion matrix saved → %s", cm_path)

        # Update checkpoint with test-set metrics and register model in registry
        from utils.checkpoint import update_checkpoint_metrics, register_model
        best_ckpt_path = out_base / "models" / cfg.output.model_filename
        update_checkpoint_metrics(
            path=best_ckpt_path,
            accuracy=metrics["overall"]["accuracy"],
            precision=metrics["overall"]["macro_precision"],
            recall=metrics["overall"]["macro_recall"],
            f1=metrics["overall"]["macro_f1"],
            roc_auc=metrics["overall"]["roc_auc"],
            device=device,
        )
        
        model_info = trainer.model.get_model_info()
        registry_path = out_base / "reports" / "model_registry.json"
        register_model(
            registry_path=registry_path,
            model_name=model_info["model_name"],
            checkpoint_path=str(best_ckpt_path),
            accuracy=metrics["overall"]["accuracy"],
            f1=metrics["overall"]["macro_f1"],
            roc_auc=metrics["overall"]["roc_auc"],
            parameter_count=model_info["total"],
            model_size_mb=model_info["model_size_mb"],
        )

    root_logger.info("Pipeline finished successfully.")
    root_logger.info("Outputs:")
    root_logger.info("  Model     : %s", out_base / "models" / cfg.output.model_filename)
    root_logger.info("  Metrics   : %s", out_base / "reports" / cfg.output.metrics_filename)
    root_logger.info("  Curves    : %s", curves_path)
    root_logger.info("  CM Plot   : %s", cm_path if not args.no_eval else "skipped")


if __name__ == "__main__":
    main()
