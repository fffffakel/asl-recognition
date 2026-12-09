"""подготовка картинки"""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance

from asl_recognition.constants import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


@dataclass(frozen=True)
class Preprocessing:
    """контракт препроцессинга, один на обучение и инференс"""

    image_size: int = IMAGE_SIZE
    rotation: float = 15.0
    flip: bool = False
    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD


def augment(image, rng, settings):
    """поворот, масштаб, сдвиг, яркость и отражение по флагу"""
    if settings.flip and rng.random() < 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)

    size = image.size[0]
    center = size / 2
    angle = np.deg2rad(rng.uniform(-settings.rotation, settings.rotation))
    scale = rng.uniform(0.9, 1.1)
    shift_x, shift_y = rng.uniform(-2, 2, size=2)
    cos, sin = np.cos(angle) / scale, np.sin(angle) / scale
    data = (
        cos,
        sin,
        center - cos * center - sin * center + shift_x,
        -sin,
        cos,
        center + sin * center - cos * center + shift_y,
    )
    image = image.transform(
        (size, size), Image.AFFINE, data, Image.BILINEAR, fillcolor=0
    )
    return ImageEnhance.Brightness(image).enhance(rng.uniform(0.8, 1.2))


def normalize(image, settings):
    """resize, /255 и нормализация в chw float32"""
    image = image.resize((settings.image_size, settings.image_size), Image.BILINEAR)
    mean = np.asarray(settings.mean, dtype=np.float32)
    std = np.asarray(settings.std, dtype=np.float32)
    array = (np.asarray(image, dtype=np.float32) / 255.0 - mean) / std
    return array.transpose(2, 0, 1).copy()


def preprocess(pixels, rng=None, settings=None):
    """784 пикселя -> картинка chw float32"""
    settings = settings or Preprocessing()
    array = np.asarray(pixels, dtype=np.uint8).reshape(28, 28)
    image = Image.fromarray(array).convert("RGB")
    if rng is not None:
        image = augment(image, rng, settings)
    return normalize(image, settings)
