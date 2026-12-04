"""Константы, общие для пайплайна данных и моделей."""

from pathlib import Path

ALPHABET = "ABCDEFGHIKLMNOPQRSTUVWXY"
NUM_CLASSES = len(ALPHABET)

# В CSV нет букв J и Z, поэтому метки идут с пропусками.
SOURCE_TO_INDEX = {
    label: index for index, label in enumerate((*range(9), *range(10, 25)))
}

SOURCE_IMAGE_SIZE = 28
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TRAIN_CSV_NAME = "sign_mnist_train.csv"
TEST_CSV_NAME = "sign_mnist_test.csv"
NUM_TRAIN_ROWS = 27455
NUM_TEST_ROWS = 7172

DATA_DIR_ENV_VAR = "ASL_DATA_DIR"
DEFAULT_DATA_DIR = Path("data")
