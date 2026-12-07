"""сборка конфига hydra"""

import os
from pathlib import Path

from hydra import compose, initialize_config_dir

from asl_recognition.constants import DATA_DIR_ENV_VAR, DEFAULT_DATA_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = PROJECT_ROOT / "configs"


def compose_config(overrides=None, config_name="config"):
    """конфиг из configs/ с учётом overrides"""
    with initialize_config_dir(config_dir=str(CONFIGS_DIR), version_base=None):
        return compose(config_name=config_name, overrides=list(overrides or []))


def resolve_path(value):
    """относительный путь считается от корня проекта"""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def resolve_data_dir(value=None):
    """явный путь из конфига, иначе ASL_DATA_DIR, иначе data/raw"""
    if value:
        return resolve_path(value)
    return resolve_path(os.environ.get(DATA_DIR_ENV_VAR, DEFAULT_DATA_DIR))
