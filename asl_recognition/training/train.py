"""обучение модели"""

import time
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint

from asl_recognition.data.datamodule import SignDataModule
from asl_recognition.data.download import download_data
from asl_recognition.models.lightning_module import SignClassifier
from asl_recognition.models.resnet import trainable_parameters

CHECKPOINTS_DIR = Path("artifacts/checkpoints")


def train(
    mode="baseline",
    epochs=10,
    batch_size=32,
    lr=0.001,
    num_workers=0,
    seed=42,
    data_dir=None,
    limit_batches=1.0,
):
    """обучает модель, возвращает сведения о чекпоинте

    limit_batches меньше единицы обрезает эпоху, это нужно для быстрых проверок
    """
    L.seed_everything(seed, workers=True)
    data = download_data(data_dir)
    datamodule = SignDataModule(
        data, batch_size=batch_size, num_workers=num_workers, seed=seed
    )
    model = SignClassifier(mode=mode, lr=lr)

    run_dir = CHECKPOINTS_DIR / mode
    checkpoint = ModelCheckpoint(
        dirpath=run_dir,
        filename="best",
        monitor="val_accuracy",
        mode="max",
        save_top_k=1,
    )
    trainer = L.Trainer(
        max_epochs=epochs,
        accelerator="auto",
        deterministic=True,
        default_root_dir=run_dir,
        callbacks=[checkpoint],
        limit_train_batches=limit_batches,
        limit_val_batches=limit_batches,
        logger=False,
    )

    started = time.perf_counter()
    trainer.fit(model, datamodule=datamodule)
    seconds = time.perf_counter() - started

    result = {
        "mode": mode,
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
