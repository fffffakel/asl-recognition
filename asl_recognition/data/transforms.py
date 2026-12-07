"""подготовка картинки"""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance

from asl_recognition.constants import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

# аугментации: то, чем реальные фото жестов отличаются друг от друга
SCALE_RANGE = (0.9, 1.1)
SHIFT_PIXELS = 2.0
BRIGHTNESS_RANGE = (0.8, 1.2)


@dataclass(frozen=True)
class Preprocessing:
    """контракт препроцессинга, один на обучение и инференс"""

    image_size: int = IMAGE_SIZE
    rotation: float = 15.0
    flip: bool = False
    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD


def augment(image, rng, rotation, flip):
    """поворот, масштаб со сдвигом, яркость и отражение по флагу"""
    if flip and rng.random() < 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)

    size = image.size[0]
    center = size / 2
    angle = np.deg2rad(rng.uniform(-rotation, rotation))
    scale = rng.uniform(*SCALE_RANGE)
    shift_x, shift_y = rng.uniform(-SHIFT_PIXELS, SHIFT_PIXELS, size=2)

    cos = np.cos(angle) / scale
    sin = np.sin(angle) / scale
    data = (
        cos,
        sin,
        center - cos * center - sin * center + shift_x,
        -sin,
        cos,
        center + sin * center - cos * center + shift_y,
    )
    image = image.transform(
        (size, size), Image.AFFINE, data, resample=Image.BILINEAR, fillcolor=0
    )
    return ImageEnhance.Brightness(image).enhance(rng.uniform(*BRIGHTNESS_RANGE))


def preprocess(pixels, rng=None, settings=None):
    """784 пикселя -> картинка chw float32"""
    settings = settings or Preprocessing()
    array = np.asarray(pixels, dtype=np.uint8)
    image = Image.fromarray(array.reshape(28, 28))
    image = image.convert("RGB")
    if rng is not None:
        image = augment(image, rng, settings.rotation, settings.flip)
    image = image.resize((settings.image_size, settings.image_size), Image.BILINEAR)

    mean = np.asarray(settings.mean, dtype=np.float32)
    std = np.asarray(settings.std, dtype=np.float32)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - mean) / std
    return array.transpose(2, 0, 1).copy()
