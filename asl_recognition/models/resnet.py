"""resnet18 под 24 класса"""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from asl_recognition.constants import NUM_CLASSES


def build_model(num_classes=NUM_CLASSES, pretrained=True, trainable_layers=("fc",)):
    """resnet18 с весами imagenet, обучаются только указанные слои"""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for layer_name in trainable_layers:
        layer = getattr(model, layer_name, None)
        if not isinstance(layer, nn.Module):
            raise ValueError(f"неизвестный слой: {layer_name}")
        for parameter in layer.parameters():
            parameter.requires_grad = True
    return model


def trainable_parameters(model):
    """обучаемые параметры"""
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
