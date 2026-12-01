"""Reproducible training, inference and saving helpers."""
import random
from pathlib import Path

import numpy as np
import torch

from src.data import transform_images
from src.models import build_model


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint(filename, device):
    data = torch.load(filename, map_location=device, weights_only=True)
    model = build_model(data["model_name"], len(data["labels"]), pretrained=False)
    model.load_state_dict(data["model_state"])
    model.to(device).eval()
    return model, data


def predict_image(model, image, labels, device, topk=3):
    x = transform_images(False)(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = model(x).softmax(dim=1).squeeze(0)
    values, indices = torch.topk(probs, min(topk, len(labels)))
    return [(labels[idx], float(val)) for idx, val in zip(indices.tolist(), values.tolist())]
