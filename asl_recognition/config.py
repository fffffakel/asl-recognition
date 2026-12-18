"""загрузка конфига"""

import os
from pathlib import Path

from hydra import compose, initialize_config_dir

from asl_recognition.constants import DATA_DIR_ENV_VAR, DEFAULT_DATA_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = PROJECT_ROOT / "configs"


def compose_config(overrides=None, config_name="config"):
    """читает конфиг из configs/"""
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        return compose(config_name=config_name, overrides=list(overrides or []))


def resolve_path(value):
    """делает путь абсолютным"""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def resolve_data_dir(value=None):
    """путь к папке с данными"""
    if value:
        return resolve_path(value)
    return resolve_path(os.environ.get(DATA_DIR_ENV_VAR, DEFAULT_DATA_DIR))
