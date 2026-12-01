"""Predict a single leaf photo using a REAL trained checkpoint."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from src.utils import load_checkpoint, predict_image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    args = p.parse_args()
    if not Path(args.checkpoint).is_file():
        raise SystemExit("Checkpoint not found: train a model first")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_checkpoint(args.checkpoint, device)
    with Image.open(args.image) as f:
        image = f.convert("RGB")
    preds = predict_image(model, image, info["labels"], device)
    print(json.dumps({"model": info["model_name"], "predictions":
                      [{"label": name, "score": value} for name, value in preds]},
                     ensure_ascii=False, indent=2))
    print("Note: these are model scores, not calibrated confidence or confirmed diagnoses.")

if __name__ == "__main__":
    main()
