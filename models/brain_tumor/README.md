# Brain Tumor MRI Classification Pipeline

A **production-quality** PyTorch training pipeline for 4-class brain tumor classification (Glioma, Meningioma, Pituitary, No Tumor) built on **ResNet-50** with extensibility for DenseNet, EfficientNet, ViT, Swin, Grad-CAM, MLflow, and FastAPI.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset
Download the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle and extract it so the folder structure matches:

```
datasets/brain_tumor/
    Training/
        glioma/
        meningioma/
        no_tumor/
        pituitary/
    Testing/
        glioma/
        meningioma/
        no_tumor/
        pituitary/
```

> **Note**: The default dataset path in the config is relative to the project root:
> `d:\PROJECTS\Medical Imaging Platform\models\brain_tumor\`

### 3. (Optional) Edit the config
```bash
# configs/resnet50.yaml
```
Key settings:
| Setting | Default | Description |
|---|---|---|
| `data.batch_size` | `32` | Training batch size |
| `data.val_split` | `0.15` | Fraction of train data used for validation |
| `training.epochs` | `50` | Max training epochs |
| `training.learning_rate` | `1e-4` | Initial AdamW LR |
| `training.early_stopping.patience` | `10` | Stop after N epochs without improvement |
| `training.seed` | `42` | Reproducibility seed |

### 4. Run training
```bash
# From the brain_tumor/ directory:
python train.py --config configs/resnet50.yaml

# Smoke-test (1 forward pass only, no training):
python train.py --config configs/resnet50.yaml --dry-run

# Override epochs:
python train.py --config configs/resnet50.yaml --epochs 20

# Resume from checkpoint:
python train.py --config configs/resnet50.yaml --resume outputs/models/best_resnet50.pth
```

---

## Project Structure

```
models/brain_tumor/
├── configs/
│   ├── resnet50.yaml        # Hyperparameters & paths
│   └── config_loader.py     # YAML → dot-access namespace
├── data/
│   ├── dataset.py           # BrainTumorDataset (auto class-discovery)
│   ├── transforms.py        # Train / val augmentation factories
│   └── loaders.py           # DataLoader builder (train/val/test split)
├── models/
│   ├── base.py              # Abstract BrainTumorClassifier
│   ├── resnet50.py          # ResNet50Classifier
│   └── factory.py           # build_model() registry
├── training/
│   ├── trainer.py           # Training loop (AdamW + ReduceLROnPlateau)
│   └── callbacks.py         # EarlyStopping, ModelCheckpoint
├── evaluation/
│   └── evaluator.py         # Metrics, confusion matrix, JSON report
├── utils/
│   ├── logger.py            # Structured logging (console + JSON file)
│   ├── seed.py              # Reproducibility (Python/NumPy/PyTorch)
│   └── visualizer.py        # Training curves & confusion matrix plots
├── outputs/                 # Auto-created at runtime
│   ├── models/best_resnet50.pth
│   ├── reports/metrics.json
│   ├── plots/training_curves.png
│   ├── plots/confusion_matrix.png
│   └── training.log
├── train.py                 # 🚀 Entry-point
└── requirements.txt
```

---

## Expected Outputs

| File | Description |
|---|---|
| `outputs/models/best_resnet50.pth` | Best checkpoint (full state dict + metadata) |
| `outputs/reports/metrics.json` | Accuracy, per-class P/R/F1, confusion matrix |
| `outputs/plots/training_curves.png` | Loss & accuracy curves with best-epoch annotation |
| `outputs/plots/confusion_matrix.png` | Normalised 4×4 confusion matrix heatmap |
| `outputs/training.log` | Newline-delimited JSON log (machine-parseable) |

---

## Extending the Pipeline

### Adding a New Model (e.g. DenseNet121)

1. Create `models/densenet121.py` subclassing `BrainTumorClassifier`
2. Implement `forward()`, `get_target_layer()`, `freeze_backbone()`
3. Register it in `models/factory.py`:
   ```python
   _REGISTRY["densenet121"] = (DenseNet121Classifier, _densenet121_kwargs)
   ```
4. Copy `configs/resnet50.yaml` → `configs/densenet121.yaml` and set `model.name: densenet121`

### Adding MLflow
```python
# In training/trainer.py, after each epoch:
import mlflow
mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)
```

### Adding Grad-CAM
```python
from pytorch_grad_cam import GradCAM
cam = GradCAM(model=model, target_layers=[model.get_target_layer()])
```

### FastAPI Deployment
```python
# Use model.predict(image_tensor) → (probs, class_idx)
probs, pred = model.predict(preprocessed_tensor.unsqueeze(0).to(device))
```

---

## Reproducibility

All randomness is seeded via `utils/seed.py`:
- Python `random` module
- NumPy
- PyTorch (CPU + CUDA)
- CUDA deterministic algorithms (`CUBLAS_WORKSPACE_CONFIG=:4096:8`)

DataLoader workers are also seeded via `worker_init_fn`.

---

## Design Decisions

| Decision | Rationale |
|---|---|
| `BrainTumorClassifier` ABC | Uniform interface for all future backbones; Grad-CAM, FastAPI, and evaluator require no changes per model |
| `build_model()` registry | Adding architectures requires 3 lines; no modification to training loop |
| Config-driven paths | No hardcoded paths anywhere; safe to move dataset |
| `WeightedRandomSampler` | Handles class imbalance automatically |
| Label smoothing (ε=0.1) | Improves calibration on small medical datasets |
| Gradient clipping (norm=1.0) | Stability for fine-tuning pretrained weights |
| `(image, label, path)` tuple | Enables Grad-CAM and error-analysis without a separate index |
