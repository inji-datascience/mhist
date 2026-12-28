"""ImageNet-pretrained ResNet with a single-logit head (positive class = SSA)."""
import torch.nn as nn
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50


def build_model(arch="resnet50", pretrained=True, freeze_backbone=False):
    if arch == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    elif arch == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    else:
        raise ValueError(f"Unknown arch {arch}")

    model.fc = nn.Linear(model.fc.in_features, 1)

    if freeze_backbone:  # linear-probe mode: only the new head trains
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("fc.")
    return model
