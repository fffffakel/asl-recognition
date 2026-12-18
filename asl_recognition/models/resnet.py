"""сеть resnet18"""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from asl_recognition.constants import NUM_CLASSES


def build_model(num_classes=NUM_CLASSES, pretrained=True, trainable_layers=("fc",)):
    """собирает resnet18 и выбирает обучаемые слои"""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for name in trainable_layers:
        layer = getattr(model, name, None)
        if not isinstance(layer, nn.Module):
            raise ValueError(f"неизвестный слой: {name}")
        for parameter in layer.parameters():
            parameter.requires_grad = True
    return model


def trainable_parameters(model):
    """список параметров, которые обучаются"""
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
