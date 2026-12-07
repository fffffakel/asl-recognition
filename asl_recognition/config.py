"""сборка конфига hydra"""

from pathlib import Path

from hydra import compose, initialize_config_dir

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
