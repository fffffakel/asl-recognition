"""оценка на test"""

from pathlib import Path

import torch
from mlflow import MlflowClient
from torchmetrics import Accuracy, ConfusionMatrix, F1Score

from asl_recognition.config import resolve_data_dir, resolve_path
from asl_recognition.constants import NUM_CLASSES
from asl_recognition.data.datamodule import SignDataModule
from asl_recognition.data.download import download_data
from asl_recognition.data.transforms import Preprocessing
from asl_recognition.models.lightning_module import SignClassifier
from asl_recognition.training.logging import ensure_server, save_confusion


def evaluate(config, checkpoint_path, run_id=None):
    """accuracy, macro f1 и матрица ошибок

    test-метрики пишутся в отдельный run, чтобы не смешиваться с validation;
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
    mode = model.mode

    datamodule = SignDataModule(
        download_data(resolve_data_dir(data.raw_dir)),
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
        "mode": mode,
        "test_accuracy": float(accuracy.compute()),
        "test_f1": float(f1.compute()),
        "confusion_matrix": confusion.compute().cpu().numpy().tolist(),
    }

    tracking_uri = config.logging.tracking_uri
    ensure_server(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(config.logging.experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(config.logging.experiment_name)
    else:
        experiment_id = experiment.experiment_id

    if run_id is None:
        run_id = client.create_run(
            experiment_id, run_name=f"evaluate-{mode}"
        ).info.run_id
    client.log_param(run_id, "checkpoint", str(checkpoint_path))
    client.log_param(run_id, "mode", mode)
    client.log_param(run_id, "source_run_id", Path(checkpoint_path).parent.name)
    client.log_metric(run_id, "test_accuracy", result["test_accuracy"])
    client.log_metric(run_id, "test_f1", result["test_f1"])

    image = save_confusion(
        result["confusion_matrix"],
        resolve_path(config.logging.plots_dir) / mode / run_id / "confusion_matrix.png",
    )
    client.log_artifact(run_id, str(image))
    client.set_terminated(run_id)

    result["run_id"] = run_id
    print({key: result[key] for key in ("test_accuracy", "test_f1", "run_id")})
    return result
