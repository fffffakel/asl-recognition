"""обучение модели"""

import time

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint

from asl_recognition.config import resolve_path
from asl_recognition.data.datamodule import SignDataModule
from asl_recognition.data.download import download_data
from asl_recognition.data.transforms import Preprocessing
from asl_recognition.models.lightning_module import SignClassifier
from asl_recognition.models.resnet import trainable_parameters


def train(config):
    """обучает модель по конфигу, возвращает сведения о чекпоинте"""
    data = config.data
    model_config = config.model
    training = config.training

    L.seed_everything(training.seed, workers=True)

    settings = Preprocessing(
        image_size=data.image_size,
        rotation=data.rotation_degrees,
        flip=data.horizontal_flip,
        mean=tuple(data.mean),
        std=tuple(data.std),
    )
    datamodule = SignDataModule(
        download_data(resolve_path(data.raw_dir)),
        batch_size=data.batch_size,
        num_workers=data.num_workers,
        seed=training.seed,
        validation_size=data.validation_size,
        settings=settings,
    )
    model = SignClassifier(
        num_classes=model_config.num_classes,
        pretrained=model_config.pretrained,
        trainable_layers=tuple(model_config.trainable_layers),
        lr=training.learning_rate,
    )

    run_dir = resolve_path(training.checkpoint_dir) / model_config.mode
    checkpoint = ModelCheckpoint(
        dirpath=run_dir,
        filename="best",
        monitor="val_accuracy",
        mode="max",
        save_top_k=1,
    )
    trainer = L.Trainer(
        max_epochs=training.max_epochs,
        accelerator=training.accelerator,
        deterministic=training.deterministic,
        default_root_dir=run_dir,
        callbacks=[checkpoint],
        limit_train_batches=training.limit_train_batches,
        limit_val_batches=training.limit_val_batches,
        logger=False,
    )

    started = time.perf_counter()
    trainer.fit(model, datamodule=datamodule)
    seconds = time.perf_counter() - started

    result = {
        "mode": model_config.mode,
        "checkpoint": str(checkpoint.best_model_path),
        "best_val_accuracy": float(checkpoint.best_model_score or 0.0),
        "trainable_parameters": sum(
            parameter.numel() for parameter in trainable_parameters(model.network)
        ),
        "device": str(trainer.strategy.root_device),
        "fit_seconds": round(seconds, 1),
    }
    print(result)
    return result
