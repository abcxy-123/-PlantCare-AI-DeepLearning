"""Train stage-1 head, then fine-tune final feature blocks on PlantVillage."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from src.data import create_loaders
from src.models import MODEL_NAMES, build_model, set_trainable
from src.utils import set_seed


def train_or_eval(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training:
        # Avoid updating running statistics in frozen BatchNorm layers.
        for layer in model.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                if not any(p.requires_grad for p in layer.parameters()):
                    layer.eval()
    running_loss, true, pred = 0., [], []
    ctx = torch.enable_grad() if training else torch.inference_mode()
    with ctx:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            running_loss += loss.item() * labels.numel()
            true.extend(labels.cpu().tolist())
            pred.extend(logits.argmax(dim=1).cpu().tolist())
    return {"loss": running_loss / len(true), "accuracy": accuracy_score(true, pred),
            "macro_f1": f1_score(true, pred, average="macro", zero_division=0)}


def run(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | model: {args.model}")
    loaders, labels = create_loaders(args.data_dir, args.batch_size, args.workers, args.seed)
    print("Samples:", {name: len(loader.dataset) for name, loader in loaders.items()},
          "| classes:", len(labels))
    model = build_model(args.model, len(labels), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    checkpoints = Path(args.checkpoint_dir); checkpoints.mkdir(parents=True, exist_ok=True)
    results = Path(args.result_dir); results.mkdir(parents=True, exist_ok=True)
    history = []; best_f1 = -1.0
    out_file = checkpoints / f"{args.model}_best.pt"
    epoch_counter = 0
    phases = [("head", args.head_epochs, False, args.head_lr),
              ("finetune", args.finetune_epochs, True, args.finetune_lr)]
    for phase, n_epochs, finetune, lr in phases:
        if n_epochs <= 0: continue
        set_trainable(model, finetune)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=lr, weight_decay=1e-4)
        for epoch in range(n_epochs):
            epoch_counter += 1
            tr = train_or_eval(model, loaders["train"], criterion, device, optimizer)
            va = train_or_eval(model, loaders["val"], criterion, device)
            record = {"epoch": epoch_counter, "phase": phase,
                      **{f"train_{key}": value for key, value in tr.items()},
                      **{f"val_{key}": value for key, value in va.items()}}
            history.append(record)
            print(f"Epoch {epoch_counter}/{args.head_epochs + args.finetune_epochs} [{phase}] "
                  f"train loss={tr['loss']:.4f} val acc={va['accuracy']:.4f} "
                  f"val macro-F1={va['macro_f1']:.4f}", flush=True)
            if va["macro_f1"] > best_f1:
                best_f1 = va["macro_f1"]
                torch.save({"model_state": model.state_dict(), "model_name": args.model,
                            "labels": labels, "seed": args.seed, "image_size": 224,
                            "best_val_macro_f1": float(best_f1)}, out_file)
    if not history:
        raise ValueError("Choose at least 1 epoch (--head-epochs or --finetune-epochs)")
    with (results / f"{args.model}_history.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["epoch"] for r in history], [r["train_accuracy"] for r in history], label="Train accuracy")
    ax.plot([r["epoch"] for r in history], [r["val_accuracy"] for r in history], label="Validation accuracy")
    ax.set(xlabel="Epoch", ylabel="Accuracy", title=f"{args.model} learning curve")
    ax.legend(); fig.tight_layout()
    fig.savefig(results / f"{args.model}_learning_curve.png", dpi=160); plt.close(fig)
    print(f"Saved best checkpoint: {out_file}; best validation macro-F1={best_f1:.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="mobilenet_v3_small", choices=MODEL_NAMES)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--result-dir", default="results")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--head-epochs", type=int, default=2)
    p.add_argument("--finetune-epochs", type=int, default=5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--finetune-lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true", help="Only for offline testing; no ImageNet weights")
    run(p.parse_args())


if __name__ == "__main__":
    main()
