"""
Inference script for Brain Tumor MRI classification.

Usage:
    python predict.py --checkpoint outputs/models/best_resnet50.pth --image sample.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).parent.resolve()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.checkpoint import load_model_for_inference

# ImageNet statistics
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)


def get_inference_transforms(image_size: int) -> transforms.Compose:
    """Deterministic preprocessing matching training's validation transforms."""
    return transforms.Compose(
        [
            # Match data/transforms.py validation logic
            transforms.Resize((int(image_size * 1.143), int(image_size * 1.143))),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )


def predict(checkpoint_path: Path | str, image_path: Path | str, device: str = "cpu") -> dict:
    # Load model and checkpoint config
    model, ckpt = load_model_for_inference(checkpoint_path, device=device)
    config = ckpt.get("config", {})
    class_names = ckpt.get("class_names", ["glioma", "meningioma", "notumor", "pituitary"])
    
    # Get image size from config dictionary
    image_size = 224
    if "data" in config and "image_size" in config["data"]:
        image_size = config["data"]["image_size"]
    elif hasattr(config, "data") and hasattr(config.data, "image_size"):
        image_size = config.data.image_size

    # Load and preprocess image
    img = Image.open(image_path).convert("RGB")
    transform = get_inference_transforms(image_size)
    tensor = transform(img).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    # Get predictions
    pred_idx = probs.argmax()
    prediction = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    # Top-3 predictions
    top_k = min(3, len(class_names))
    top_indices = probs.argsort()[::-1][:top_k]
    top_3_predictions = [
        {"class": class_names[idx], "confidence": float(probs[idx])}
        for idx in top_indices
    ]

    return {
        "prediction": prediction,
        "confidence": confidence,
        "top_3_predictions": top_3_predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference on a single brain MRI image.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pth checkpoint")
    parser.add_argument("--image", type=str, required=True, help="Path to input MRI image (e.g. sample.jpg)")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run inference on (cpu or cuda)")
    args = parser.parse_args()

    try:
        result = predict(args.checkpoint, args.image, device=args.device)
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
