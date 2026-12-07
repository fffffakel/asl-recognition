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
        num_classes=NUM_CLASSES,
        pretrained=True,
        trainable_layers=("fc",),
        lr=0.001,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.trainable_layers = tuple(trainable_layers)
        self.lr = lr
        self.network = build_model(num_classes, pretrained, self.trainable_layers)
        self.loss = nn.CrossEntropyLoss()
        for stage in ("train", "val", "test"):
            setattr(
                self,
                f"{stage}_accuracy",
                Accuracy(task="multiclass", num_classes=num_classes, average="micro"),
            )
            setattr(
                self,
                f"{stage}_f1",
                F1Score(task="multiclass", num_classes=num_classes, average="macro"),
            )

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
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_index):
        self._shared_step(batch, "val")

    def test_step(self, batch, batch_index):
        self._shared_step(batch, "test")

    def _shared_step(self, batch, stage):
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
        return torch.optim.SGD(trainable_parameters(self.network), lr=self.lr)
