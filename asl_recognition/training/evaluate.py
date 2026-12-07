"""оценка на test"""

import torch
from torchmetrics import Accuracy, ConfusionMatrix, F1Score

from asl_recognition.config import resolve_path
from asl_recognition.constants import NUM_CLASSES
from asl_recognition.data.datamodule import SignDataModule
from asl_recognition.data.download import download_data
from asl_recognition.data.transforms import Preprocessing
from asl_recognition.models.lightning_module import SignClassifier


def evaluate(config, checkpoint_path):
    """accuracy, macro f1 и матрица ошибок

    строки и столбцы матрицы идут в порядке constants.ALPHABET
    """
    data = config.data
    settings = Preprocessing(
        image_size=data.image_size,
        rotation=data.rotation_degrees,
        flip=data.horizontal_flip,
        mean=tuple(data.mean),
        std=tuple(data.std),
    )

    model = SignClassifier.load_from_checkpoint(checkpoint_path)
    model.eval()

    datamodule = SignDataModule(
        download_data(resolve_path(data.raw_dir)),
        batch_size=data.batch_size,
        validation_size=data.validation_size,
        settings=settings,
    )
    datamodule.setup()

    accuracy = Accuracy(task="multiclass", num_classes=NUM_CLASSES, average="micro")
    f1 = F1Score(task="multiclass", num_classes=NUM_CLASSES, average="macro")
    confusion = ConfusionMatrix(task="multiclass", num_classes=NUM_CLASSES)

    with torch.no_grad():
        for images, labels in datamodule.test_dataloader():
            logits = model(images)
            accuracy(logits, labels)
            f1(logits, labels)
            confusion(logits, labels)

    result = {
        "test_accuracy": float(accuracy.compute()),
        "test_f1": float(f1.compute()),
        "confusion_matrix": confusion.compute().cpu().numpy().tolist(),
    }
    print({key: result[key] for key in ("test_accuracy", "test_f1")})
    return result
