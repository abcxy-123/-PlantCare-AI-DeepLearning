"""Evaluate a trained model on untouched official PlantVillage test images."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)

from src.data import test_loader
from src.utils import load_checkpoint


def evaluate(checkpoint, data_dir, result_dir, batch_size=32, workers=2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_checkpoint(checkpoint, device)
    loader = test_loader(data_dir, info["labels"], batch_size, workers)
    true, pred, elapsed = [], [], 0.0
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            start = perf_counter()
            logits = model(inputs)
            if device.type == "cuda": torch.cuda.synchronize()
            elapsed += perf_counter() - start
            true.extend(targets.tolist())
            pred.extend(logits.argmax(dim=1).cpu().tolist())
    labels = info["labels"]
    result = {
        "model": info["model_name"],
        "n_test": len(true),
        "n_classes": len(labels),
        "accuracy": accuracy_score(true, pred),
        "macro_precision": precision_score(true, pred, average="macro", zero_division=0),
        "macro_recall": recall_score(true, pred, average="macro", zero_division=0),
        "macro_f1": f1_score(true, pred, average="macro", zero_division=0),
        "seconds_per_image_model_only": elapsed / len(true),
    }
    out = Path(result_dir); out.mkdir(parents=True, exist_ok=True)
    name = info["model_name"]
    (out / f"{name}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = classification_report(true, pred, labels=list(range(len(labels))),
                                   target_names=labels, output_dict=True, zero_division=0)
    with (out / f"{name}_per_class.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "f1-score", "support"])
        writer.writeheader()
        for class_name in labels:
            writer.writerow({"class": class_name, **report[class_name]})
    matrix = confusion_matrix(true, pred, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(max(9, len(labels)*0.3), max(8, len(labels)*0.3)))
    img = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(img, ax=ax)
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
           xticklabels=labels, yticklabels=labels, xlabel="Predicted", ylabel="True",
           title=f"{name} – PlantVillage test confusion matrix")
    ax.tick_params(axis="x", labelrotation=90, labelsize=6)
    ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout(); fig.savefig(out / f"{name}_confusion_matrix.png", dpi=160); plt.close(fig)
    print(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--result-dir", default="results")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    evaluate(a.checkpoint, a.data_dir, a.result_dir, a.batch_size, a.workers)


if __name__ == "__main__":
    main()
