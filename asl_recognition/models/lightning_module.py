"""lightning-модуль классификатора"""

import lightning as L
import torch
import torch.nn as nn
from torchmetrics import Accuracy, F1Score

from asl_recognition.constants import NUM_CLASSES
from asl_recognition.models.resnet import build_model, trainable_parameters


class SignClassifier(L.LightningModule):
    """crossentropy по logits, accuracy (micro) и f1 (macro)"""

    def __init__(
        self,
        mode="baseline",
        num_classes=NUM_CLASSES,
        pretrained=True,
        trainable_layers=("fc",),
        lr=0.001,
        optimizer="sgd",
    ):
        super().__init__()
        self.save_hyperparameters()
        self.mode = mode
        self.lr = lr
        self.optimizer = optimizer
        self.network = build_model(num_classes, pretrained, tuple(trainable_layers))
        self.loss = nn.CrossEntropyLoss()
        for stage in ("train", "val", "test"):
            setattr(self, f"{stage}_accuracy", _metric(Accuracy, num_classes, "micro"))
            setattr(self, f"{stage}_f1", _metric(F1Score, num_classes, "macro"))

    def forward(self, images):
        return self.network(images)

    def train(self, mode=True):
        """держит замороженные batchnorm в eval"""
        super().train(mode)
        for module in self.network.modules():
            if isinstance(module, nn.BatchNorm2d):
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()
        return self

    def training_step(self, batch, batch_index):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_index):
        self._step(batch, "val")

    def test_step(self, batch, batch_index):
        self._step(batch, "test")

    def _step(self, batch, stage):
        """метрики обновляются на батче, а в лог уходит сам объект метрики

        так lightning считает значение по всей эпохе, а не среднее по батчам
        """
        images, labels = batch
        logits = self(images)
        loss = self.loss(logits, labels)
        accuracy = getattr(self, f"{stage}_accuracy")
        f1 = getattr(self, f"{stage}_f1")
        accuracy(logits, labels)
        f1(logits, labels)

        batch_size = len(labels)
        self.log(f"{stage}_loss", loss, on_epoch=True, batch_size=batch_size)
        self.log(f"{stage}_accuracy", accuracy, on_epoch=True, batch_size=batch_size)
        self.log(f"{stage}_f1", f1, on_epoch=True, batch_size=batch_size)
        return loss

    def configure_optimizers(self):
        parameters = trainable_parameters(self.network)
        if self.optimizer == "sgd":
            return torch.optim.SGD(parameters, lr=self.lr)
        if self.optimizer == "adam":
            return torch.optim.Adam(parameters, lr=self.lr)
        raise ValueError(f"неизвестный оптимизатор: {self.optimizer}")


def _metric(metric_class, num_classes, average):
    return metric_class(task="multiclass", num_classes=num_classes, average=average)
