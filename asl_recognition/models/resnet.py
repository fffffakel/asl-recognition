"""resnet18 под 24 класса"""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from asl_recognition.constants import NUM_CLASSES


def build_model(num_classes=NUM_CLASSES, mode="baseline"):
    """resnet18 с весами imagenet, режимы baseline и finetune"""
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    for parameter in model.parameters():
        parameter.requires_grad = False

    blocks = {"baseline": [model.fc], "finetune": [model.layer4, model.fc]}
    if mode not in blocks:
        raise ValueError(f"неизвестный режим: {mode}")
    for block in blocks[mode]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    return model


def trainable_parameters(model):
    """обучаемые параметры"""
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
