"""Подготовка картинки, общая для обучения, проверки и инференса."""

import numpy as np
from PIL import Image, ImageEnhance

from asl_recognition.constants import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SOURCE_IMAGE_SIZE,
)

# Аугментации: то, чем реальные фотографии жестов отличаются друг от друга.
MAX_ROTATION_DEGREES = 15.0
SCALE_RANGE = (0.9, 1.1)
SHIFT_PIXELS = 2.0
BRIGHTNESS_RANGE = (0.8, 1.2)

MEAN = np.asarray(IMAGENET_MEAN, dtype=np.float32)
STD = np.asarray(IMAGENET_STD, dtype=np.float32)


def augment(image, rng):
    """Поворот, масштаб со сдвигом и яркость.

    Поворот и масштаб делаются одним аффинным преобразованием, чтобы картинка
    не размывалась дважды.
    """
    size = image.size[0]
    center = size / 2
    angle = np.deg2rad(rng.uniform(-MAX_ROTATION_DEGREES, MAX_ROTATION_DEGREES))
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


def preprocess(pixels, rng=None):
    """784 пикселя -> картинка CHW float32.

    Аугментации включаются только при переданном rng, поэтому проверка и
    инференс остаются без случайности.
    """
    array = np.asarray(pixels, dtype=np.uint8)
    image = Image.fromarray(array.reshape(SOURCE_IMAGE_SIZE, SOURCE_IMAGE_SIZE))
    image = image.convert("RGB")
    if rng is not None:
        image = augment(image, rng)
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return array.transpose(2, 0, 1).copy()
