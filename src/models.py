"""Two trainable convolutional models for PlantVillage leaf classification."""
import torch
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    EfficientNet_B0_Weights,
    mobilenet_v3_small,
    efficientnet_b0,
)

MODEL_NAMES = ("mobilenet_v3_small", "efficientnet_b0")


def build_model(name: str, num_classes: int, pretrained: bool = True) -> torch.nn.Module:
    if name == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, num_classes
        )
    elif name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, num_classes
        )
    else:
        raise ValueError(f"Unsupported model: {name}; choose from {MODEL_NAMES}")
    return model


def set_trainable(model: torch.nn.Module, finetune: bool) -> None:
    """Stage 1: classifier; stage 2: classifier + last 3 feature blocks."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    if finetune:
        for block in list(model.features.children())[-3:]:
            for p in block.parameters():
                p.requires_grad = True
