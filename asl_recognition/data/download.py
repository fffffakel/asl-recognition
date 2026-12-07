"""получение данных через dvc"""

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


def files_present(raw_dir):
    """оба csv на месте и не пустые"""
    paths = [raw_dir / TRAIN_CSV_NAME, raw_dir / TEST_CSV_NAME]
    return all(path.exists() and path.stat().st_size > 0 for path in paths)


def download_data(data_dir=None):
    """папка с csv, при необходимости тянет из dvc"""
    raw_dir = Path(data_dir or os.environ.get(DATA_DIR_ENV_VAR, DEFAULT_DATA_DIR))
    if files_present(raw_dir):
        return raw_dir

    subprocess.run([sys.executable, "-m", "dvc", "pull", "data/raw"], check=False)
    if files_present(raw_dir):
        return raw_dir

    raise RuntimeError(
        f"Нет данных в {raw_dir}. Сделайте `uv run dvc pull` или положите "
        f"{TRAIN_CSV_NAME} и {TEST_CSV_NAME} вручную. Датасет: {KAGGLE_URL}"
    )
