"""данные для обучения"""

import os
from pathlib import Path

import lightning as L
import numpy as np
from torch.utils.data import DataLoader, Subset

from asl_recognition.constants import (
    DATA_DIR_ENV_VAR,
    DEFAULT_DATA_DIR,
    NUM_CLASSES,
    TEST_CSV_NAME,
    TRAIN_CSV_NAME,
)
from asl_recognition.data.dataset import SignLanguageMNIST


def stratified_split(labels, val_fraction=0.2, seed=42, num_classes=NUM_CLASSES):
    """делит индексы на train и val"""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=num_classes)
    exact = counts * val_fraction
    val_counts = np.floor(exact).astype(int)

    # остаток от округления отдаём классам с большей дробью
    missing = round(labels.size * val_fraction) - int(val_counts.sum())
    for class_index in np.argsort(-(exact - val_counts))[:missing]:
        val_counts[class_index] += 1

    rng = np.random.default_rng(seed)
    train_indices, val_indices = [], []
    for class_index in range(num_classes):
        indices = np.flatnonzero(labels == class_index)
        rng.shuffle(indices)
        border = int(val_counts[class_index])
        val_indices.append(indices[:border])
        train_indices.append(indices[border:])

    return np.sort(np.concatenate(train_indices)), np.sort(np.concatenate(val_indices))


class SignDataModule(L.LightningDataModule):
    """загрузчики train, val и test"""

    def __init__(
        self,
        data_dir=None,
        batch_size=32,
        num_workers=0,
        seed=42,
        validation_size=0.2,
        settings=None,
        train_file=TRAIN_CSV_NAME,
        test_file=TEST_CSV_NAME,
        num_classes=NUM_CLASSES,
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
        self.train_file = train_file
        self.test_file = test_file
        self.num_classes = num_classes

    def setup(self, stage=None):
        if hasattr(self, "train_dataset"):
            return
        train_csv = self.data_dir / self.train_file
        augmented = SignLanguageMNIST(train_csv, True, self.seed, self.settings)
        evaluation = SignLanguageMNIST(
            train_csv, seed=self.seed, settings=self.settings
        )
        train_indices, val_indices = stratified_split(
            evaluation.labels,
            self.validation_size,
            self.seed,
            self.num_classes,
        )
        self.train_dataset = Subset(augmented, train_indices)
        self.val_dataset = Subset(evaluation, val_indices)
        self.test_dataset = SignLanguageMNIST(
            self.data_dir / self.test_file, settings=self.settings
        )

    def _loader(self, dataset, shuffle=False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
        )

    def train_dataloader(self):
        return self._loader(self.train_dataset, True)

    def val_dataloader(self):
        return self._loader(self.val_dataset)

    def test_dataloader(self):
        return self._loader(self.test_dataset)
