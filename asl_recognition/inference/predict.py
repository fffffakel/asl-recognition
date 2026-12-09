"""предсказание по изображению

модуль не импортирует torch и lightning: только numpy, pillow, onnxruntime
"""

import json
import subprocess
import sys
from pathlib import Path

import onnxruntime

from asl_recognition.config import resolve_path
from asl_recognition.inference.postprocessing import decode
from asl_recognition.inference.preprocessing import load_image, settings_from_metadata


def ensure_model(config):
    """файлы модели на месте или подтягиваются из dvc"""
    onnx_path = resolve_path(config.inference.model_path)
    metadata_path = resolve_path(config.inference.metadata_path)

    if not onnx_path.exists() or not metadata_path.exists():
        subprocess.run(
            [sys.executable, "-m", "dvc", "pull", "artifacts/onnx.dvc"], check=False
        )

    if not onnx_path.exists():
        raise RuntimeError(
            f"нет модели {onnx_path}. Соберите её командой "
            "`uv run asl export --model=finetune` или сделайте "
            "`uv run dvc pull artifacts/onnx.dvc`"
        )
    if not metadata_path.exists():
        raise RuntimeError(f"нет метаданных {metadata_path} рядом с моделью")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return onnx_path, metadata


def predict(image_path, config):
    """буква и вероятность для одной картинки"""
    onnx_path, metadata = ensure_model(config)
    session = onnxruntime.InferenceSession(
        str(onnx_path), providers=list(config.inference.providers)
    )

    settings = settings_from_metadata(metadata)
    batch = load_image(image_path, settings)
    if batch.shape[1:] != (3, settings.image_size, settings.image_size):
        raise ValueError(f"неожиданная форма входа: {batch.shape}")

    logits = session.run(["logits"], {"images": batch})[0][0]
    return decode(logits, metadata["alphabet"])


def repository_ready(config):
    """проверка, что файлы модели есть на диске"""
    onnx_path = resolve_path(config.inference.model_path)
    return Path(onnx_path).exists()
