"""разбиение на train/val и datamodule"""

import os
from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from asl_recognition.constants import (
    DATA_DIR_ENV_VAR,
    DEFAULT_DATA_DIR,
    NUM_CLASSES,
    TEST_CSV_NAME,
    TRAIN_CSV_NAME,
)
from asl_recognition.data.dataset import SignLanguageMNIST


def stratified_split(labels, val_fraction=0.2, seed=42):
    """делит индексы на train/val по классам"""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=NUM_CLASSES)

    # сначала округляем вниз, потом отдаём остаток классам с большей дробью,
    # чтобы в val попало ровно val_fraction от всех данных
    exact = counts * val_fraction
    val_counts = np.floor(exact).astype(int)
    missing = round(labels.size * val_fraction) - int(val_counts.sum())
    for class_index in np.argsort(-(exact - val_counts))[:missing]:
        val_counts[class_index] += 1

    rng = np.random.default_rng(seed)
    train_indices = []
    val_indices = []
    for class_index in range(NUM_CLASSES):
        indices = np.flatnonzero(labels == class_index)
        rng.shuffle(indices)
        border = int(val_counts[class_index])
        val_indices.append(indices[:border])
        train_indices.append(indices[border:])

    return np.sort(np.concatenate(train_indices)), np.sort(np.concatenate(val_indices))


def seed_worker(worker_id):
    """свой rng каждому воркеру

    функция на уровне модуля: на windows dataloader стартует воркеры через
    spawn и не умеет паковать локальные функции
    """
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    dataset = info.dataset
    if isinstance(dataset, Subset):
        dataset = dataset.dataset
    dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)


class SignDataModule(L.LightningDataModule):
    """train, val и test загрузчики"""

    def __init__(
        self,
        data_dir=None,
        batch_size=32,
        num_workers=0,
        seed=42,
        validation_size=0.2,
        settings=None,
    ):
        super().__init__()
        self.data_dir = Path(
            data_dir or os.environ.get(DATA_DIR_ENV_VAR, DEFAULT_DATA_DIR)
        )
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.validation_size = validation_size
        self.settings = settings

    def setup(self, stage=None):
        if hasattr(self, "train_dataset"):
            return
        train_csv = self.data_dir / TRAIN_CSV_NAME
        self.augmented = SignLanguageMNIST(
            train_csv, augment=True, seed=self.seed, settings=self.settings
        )
        evaluation = SignLanguageMNIST(
            train_csv, seed=self.seed, settings=self.settings
        )

        train_indices, val_indices = stratified_split(
            evaluation.labels, self.validation_size, self.seed
        )
        self.train_dataset = Subset(self.augmented, train_indices)
        self.val_dataset = Subset(evaluation, val_indices)
        self.test_dataset = SignLanguageMNIST(
            self.data_dir / TEST_CSV_NAME, settings=self.settings
        )

    def _make_loader(self, dataset, shuffle=False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            worker_init_fn=seed_worker,
        )

    def train_dataloader(self):
        return self._make_loader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._make_loader(self.val_dataset)

    def test_dataloader(self):
        return self._make_loader(self.test_dataset)
