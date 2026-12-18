"""обучение"""

import json
import platform
import time

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import OmegaConf

from asl_recognition.config import resolve_data_dir, resolve_path
from asl_recognition.data.datamodule import SignDataModule
from asl_recognition.data.download import download_data
from asl_recognition.data.transforms import Preprocessing
from asl_recognition.models.lightning_module import SignClassifier
from asl_recognition.models.resnet import trainable_parameters
from asl_recognition.training.logging import (
    EpochProgress,
    MetricsHistory,
    ensure_server,
    git_info,
    save_plots,
)


def train(config):
    """обучает модель и пишет результаты в mlflow"""
    data, model_config, training = config.data, config.model, config.training
    L.seed_everything(training.seed, workers=True)

    settings = Preprocessing(
        image_size=data.image_size,
        rotation=data.rotation_degrees,
        flip=data.horizontal_flip,
        mean=tuple(data.mean),
        std=tuple(data.std),
    )
    datamodule = SignDataModule(
        download_data(resolve_data_dir(data.raw_dir), data.train_file, data.test_file),
        batch_size=data.batch_size,
        num_workers=data.num_workers,
        seed=training.seed,
        validation_size=data.validation_size,
        settings=settings,
        train_file=data.train_file,
        test_file=data.test_file,
        num_classes=model_config.num_classes,
    )
    model = SignClassifier(
        mode=model_config.mode,
        num_classes=model_config.num_classes,
        pretrained=model_config.pretrained,
        trainable_layers=tuple(model_config.trainable_layers),
        lr=training.learning_rate,
        optimizer=training.optimizer,
    )

    ensure_server(config.logging.tracking_uri)
    logger = MLFlowLogger(
        experiment_name=config.logging.experiment_name,
        tracking_uri=config.logging.tracking_uri,
        run_name=f"{model_config.mode}-{time.strftime('%Y%m%d-%H%M%S')}",
    )
    # каждый запуск пишет в свою папку с run_id, старые чекпоинты не теряются
    run_dir = resolve_path(training.checkpoint_dir) / model_config.mode / logger.run_id
    plots_dir = (
        resolve_path(config.logging.plots_dir) / model_config.mode / logger.run_id
    )
    history = MetricsHistory()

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
        callbacks=[checkpoint, history, EpochProgress(training.max_epochs)],
        limit_train_batches=training.limit_train_batches,
        limit_val_batches=training.limit_val_batches,
        logger=logger,
    )

    started = time.perf_counter()
    trainer.fit(model, datamodule=datamodule)
    seconds = time.perf_counter() - started

    trainable = sum(p.numel() for p in trainable_parameters(model.network))
    commit, dirty = git_info()
    logger.log_hyperparams(
        {
            "mode": model_config.mode,
            "seed": training.seed,
            "max_epochs": training.max_epochs,
            "learning_rate": training.learning_rate,
            "optimizer": training.optimizer,
            "batch_size": data.batch_size,
            "image_size": data.image_size,
            "trainable_parameters": trainable,
            "device": str(trainer.strategy.root_device),
            "git.commit": commit,
            "git.dirty": str(dirty),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "lightning": L.__version__,
            "numpy": np.__version__,
            "config": json.dumps(OmegaConf.to_container(config, resolve=True)),
        }
    )
    logger.log_metrics({"fit_seconds": round(seconds, 1)})
    for path in save_plots(history.history, plots_dir):
        logger.experiment.log_artifact(logger.run_id, str(path))

    result = {
        "mode": model_config.mode,
        "run_id": logger.run_id,
        "checkpoint": str(checkpoint.best_model_path),
        "best_val_accuracy": float(checkpoint.best_model_score or 0.0),
        "trainable_parameters": trainable,
        "device": str(trainer.strategy.root_device),
        "fit_seconds": round(seconds, 1),
        "plots_dir": str(plots_dir),
    }
    print(result)
    return result
