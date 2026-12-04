"""Тесты пайплайна данных."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from asl_recognition.constants import (
    ALPHABET,
    IMAGE_SIZE,
    NUM_CLASSES,
    NUM_TEST_ROWS,
    NUM_TRAIN_ROWS,
    SOURCE_TO_INDEX,
    TEST_CSV_NAME,
    TRAIN_CSV_NAME,
)
from asl_recognition.data.datamodule import SignDataModule, stratified_split
from asl_recognition.data.dataset import PIXEL_COUNT, SignLanguageMNIST, read_csv
from asl_recognition.data.transforms import preprocess

HEADER = ["label", *(f"pixel{i}" for i in range(1, PIXEL_COUNT + 1))]


def write_csv(path, labels, pixel=128):
    """Создаёт маленький CSV нужного формата для тестов."""
    with path.open("w", newline="", encoding="utf-8") as file:
        rows = csv.writer(file)
        rows.writerow(HEADER)
        for label in labels:
            rows.writerow([label, *([pixel] * PIXEL_COUNT)])
    return path


def test_all_labels_map_to_letters():
    assert sorted(SOURCE_TO_INDEX.values()) == list(range(NUM_CLASSES))
    assert [ALPHABET[index] for index in SOURCE_TO_INDEX.values()] == list(ALPHABET)


def test_read_csv_converts_labels_and_pixels(tmp_path):
    pixels, labels = read_csv(write_csv(tmp_path / "train.csv", [0, 10, 24]))

    assert pixels.shape == (3, PIXEL_COUNT)
    assert pixels.dtype == np.uint8
    assert labels.tolist() == [0, 9, 23]


@pytest.mark.parametrize("label", [9, 25])
def test_read_csv_rejects_skipped_letters(tmp_path, label):
    with pytest.raises(ValueError):
        read_csv(write_csv(tmp_path / "bad.csv", [label]))


def test_read_csv_rejects_pixels_out_of_range(tmp_path):
    with pytest.raises(ValueError):
        read_csv(write_csv(tmp_path / "bad.csv", [0], pixel=300))


def test_stratified_split_is_stratified_and_reproducible():
    labels = np.repeat(np.arange(NUM_CLASSES), 37)

    train_indices, val_indices = stratified_split(labels, 0.2, seed=42)
    repeat_train, repeat_val = stratified_split(labels, 0.2, seed=42)

    assert np.array_equal(train_indices, repeat_train)
    assert np.array_equal(val_indices, repeat_val)
    assert len(train_indices) + len(val_indices) == labels.size
    assert np.intersect1d(train_indices, val_indices).size == 0
    for class_index in range(NUM_CLASSES):
        assert (labels[val_indices] == class_index).sum() in (7, 8)


def test_dataset_returns_float_image_and_long_label(tmp_path):
    dataset = SignLanguageMNIST(write_csv(tmp_path / "train.csv", [0]))

    image, label = dataset[0]

    assert image.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert image.dtype.is_floating_point
    assert label.dtype.is_floating_point is False


def test_preprocess_is_stable_and_augmentation_depends_on_seed(tmp_path):
    pixels, _ = read_csv(write_csv(tmp_path / "train.csv", [0], pixel=200))

    assert np.array_equal(preprocess(pixels[0]), preprocess(pixels[0]))
    first = preprocess(pixels[0], np.random.default_rng(0))
    second = preprocess(pixels[0], np.random.default_rng(0))
    other = preprocess(pixels[0], np.random.default_rng(1))
    assert first.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert np.isfinite(first).all()
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_transforms_import_without_torch():
    code = "import sys, asl_recognition.data.transforms;print('torch' in sys.modules)"

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "False"


def test_datamodule_builds_all_loaders(tmp_path):
    labels = list(SOURCE_TO_INDEX) * 10
    write_csv(tmp_path / TRAIN_CSV_NAME, labels)
    write_csv(tmp_path / TEST_CSV_NAME, labels[:50])

    datamodule = SignDataModule(tmp_path, batch_size=8)
    datamodule.setup()

    images, targets = next(iter(datamodule.train_dataloader()))
    assert images.shape == (8, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert targets.dtype.is_floating_point is False
    assert len(datamodule.train_dataset) + len(datamodule.val_dataset) == 240
    assert len(datamodule.test_dataset) == 50


@pytest.mark.integration
def test_real_csv_files():
    data_dir = os.environ.get("ASL_DATA_DIR")
    if not data_dir:
        pytest.skip("ASL_DATA_DIR не задан")
    data_path = Path(data_dir)

    train_pixels, train_labels = read_csv(data_path / TRAIN_CSV_NAME)
    test_pixels, test_labels = read_csv(data_path / TEST_CSV_NAME)

    assert train_pixels.shape == (NUM_TRAIN_ROWS, PIXEL_COUNT)
    assert test_pixels.shape == (NUM_TEST_ROWS, PIXEL_COUNT)
    assert set(np.unique(train_labels)) == set(range(NUM_CLASSES))
    assert set(np.unique(test_labels)) == set(range(NUM_CLASSES))

    train_indices, val_indices = stratified_split(train_labels, 0.2, seed=42)
    assert (len(train_indices), len(val_indices)) == (21964, 5491)
    assert np.intersect1d(train_indices, val_indices).size == 0

    # В датасете есть точные дубликаты, числа описаны в отчёте по этапу.
    shared_test = np.intersect1d(
        np.unique(train_pixels, axis=0), np.unique(test_pixels, axis=0)
    ).shape[0]
    shared_val = np.intersect1d(
        np.unique(train_pixels[train_indices], axis=0),
        np.unique(train_pixels[val_indices], axis=0),
    ).shape[0]
    print(f"одинаковые картинки: train/test {shared_test}, train/val {shared_val}")
    assert (shared_test, shared_val) == (256, 256)

    datamodule = SignDataModule(data_path, batch_size=32)
    datamodule.setup()
    images, targets = next(iter(datamodule.train_dataloader()))
    assert images.shape == (32, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert images.dtype.is_floating_point
    assert targets.dtype.is_floating_point is False
