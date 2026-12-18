"""скачивание данных"""

import os
import subprocess
import sys
from pathlib import Path

from asl_recognition.constants import (
    DATA_DIR_ENV_VAR,
    DEFAULT_DATA_DIR,
    TEST_CSV_NAME,
    TRAIN_CSV_NAME,
)

KAGGLE_URL = "https://www.kaggle.com/datasets/datamunge/sign-language-mnist"


def files_present(raw_dir, train_file=TRAIN_CSV_NAME, test_file=TEST_CSV_NAME):
    """проверяет, что файлы на месте"""
    paths = [raw_dir / train_file, raw_dir / test_file]
    return all(path.exists() and path.stat().st_size > 0 for path in paths)


def download_data(data_dir=None, train_file=TRAIN_CSV_NAME, test_file=TEST_CSV_NAME):
    """возвращает папку с данными"""
    raw_dir = Path(data_dir or os.environ.get(DATA_DIR_ENV_VAR, DEFAULT_DATA_DIR))
    if files_present(raw_dir, train_file, test_file):
        return raw_dir

    subprocess.run([sys.executable, "-m", "dvc", "pull", "data/raw"], check=False)
    if files_present(raw_dir, train_file, test_file):
        return raw_dir

    raise RuntimeError(
        f"Нет данных в {raw_dir}. Сделайте `uv run dvc pull` или положите "
        f"{train_file} и {test_file} вручную. Датасет: {KAGGLE_URL}"
    )
