"""подготовка изображения для инференса

используется та же нормализация, что при оценке, torch не нужен
"""

from pathlib import Path

import numpy as np
from PIL import Image

from asl_recognition.data.transforms import Preprocessing, normalize


def settings_from_metadata(metadata):
    """контракт препроцессинга из metadata.json"""
    return Preprocessing(
        image_size=metadata["image_size"],
        rotation=0.0,
        flip=False,
        mean=tuple(metadata["mean"]),
        std=tuple(metadata["std"]),
    )


def load_image(path, settings):
    """png или jpeg -> батч из одного примера, float32 chw"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"нет файла: {path}")
    try:
        image = Image.open(path).convert("RGB")
    except OSError as error:
        raise ValueError(f"не удалось прочитать изображение {path}: {error}") from error
    array = normalize(image, settings)
    return np.ascontiguousarray(array[None, ...], dtype=np.float32)
