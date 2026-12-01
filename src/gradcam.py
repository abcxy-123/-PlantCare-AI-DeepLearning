"""Grad-CAM attention visualization for torchvision convolutional classifiers."""

import matplotlib
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.data import transform_images


def make_gradcam(model, image: Image.Image, device):
    """Return PIL overlay of model's attention for its predicted class."""
    saved = {}

    def capture(_module, _inputs, output):
        saved["features"] = output
        output.register_hook(lambda grad: saved.__setitem__("gradients", grad))

    handle = model.features[-1].register_forward_hook(capture)
    try:
        x = transform_images(False)(image.convert("RGB")).unsqueeze(0).to(device)
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scores = model(x)
            class_id = int(scores.argmax(dim=1).item())
            scores[0, class_id].backward()
        feats = saved["features"].detach()
        grads = saved["gradients"].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        attention = (weights * feats).sum(dim=1, keepdim=True).relu()
        attention = F.interpolate(attention, size=(224, 224), mode="bilinear", align_corners=False)
        heat = attention[0, 0].cpu().numpy()
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        original = image.convert("RGB").resize((224, 224))
        rgb = np.asarray(original, dtype=np.float32) / 255.0
        colors = matplotlib.colormaps["jet"](heat)[..., :3]
        overlay = np.uint8(np.clip(0.55 * rgb + 0.45 * colors, 0, 1) * 255)
        return Image.fromarray(overlay)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
