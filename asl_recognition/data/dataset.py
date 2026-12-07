"""датасет sign language mnist"""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from asl_recognition.constants import SOURCE_TO_INDEX
from asl_recognition.data.transforms import preprocess

PIXEL_COUNT = 784


def read_csv(path):
    """читает csv, возвращает пиксели и метки"""
    rows = list(csv.reader(Path(path).read_text(encoding="utf-8").splitlines()))[1:]
    if not rows:
        raise ValueError(f"{path}: нет данных")

    labels = [int(row[0]) for row in rows]
    unknown = {label for label in labels if label not in SOURCE_TO_INDEX}
    if unknown:
        raise ValueError(f"{path}: неизвестные метки {sorted(unknown)}")

    pixels = np.array([row[1:] for row in rows], dtype=np.int16)
    if pixels.shape[1] != PIXEL_COUNT:
        raise ValueError(f"{path}: нужно {PIXEL_COUNT} пикселей в строке")
    if pixels.min() < 0 or pixels.max() > 255:
        raise ValueError(f"{path}: пиксели вне диапазона 0..255")

    return pixels.astype(np.uint8), np.array(
        [SOURCE_TO_INDEX[label] for label in labels]
    )


class SignLanguageMNIST(Dataset):
    """одна csv-выборка"""

    def __init__(self, path, augment=False, seed=42, settings=None):
        self.pixels, self.labels = read_csv(path)
        self.augment = augment
        self.settings = settings
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        rng = self.rng if self.augment else None
        image = preprocess(self.pixels[index], rng, self.settings)
        return torch.from_numpy(image), torch.tensor(self.labels[index])
