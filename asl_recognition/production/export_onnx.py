"""сохранение модели в onnx"""

import json
from pathlib import Path

import torch

from asl_recognition.config import resolve_data_dir, resolve_path
from asl_recognition.constants import ALPHABET
from asl_recognition.data.dataset import SignLanguageMNIST
from asl_recognition.data.transforms import Preprocessing
from asl_recognition.models.lightning_module import SignClassifier

TOLERANCE = {"atol": 1e-4, "rtol": 1e-3}


def latest_checkpoint(mode, checkpoint_dir="artifacts/checkpoints"):
    """находит последний чекпоинт"""
    paths = sorted(
        resolve_path(checkpoint_dir).glob(f"{mode}/*/best.ckpt"),
        key=lambda path: path.stat().st_mtime,
    )
    if not paths:
        raise FileNotFoundError(f"нет чекпоинтов режима {mode} в {checkpoint_dir}")
    return paths[-1]


def load_model(checkpoint_path):
    """загружает модель из чекпоинта"""
    model = SignClassifier.load_from_checkpoint(
        checkpoint_path, pretrained=False, map_location="cpu"
    )
    return model.eval()


def sample_images(config, count=8):
    """берёт примеры из test"""
    data = config.data
    settings = Preprocessing(
        image_size=data.image_size, mean=tuple(data.mean), std=tuple(data.std)
    )
    dataset = SignLanguageMNIST(
        resolve_data_dir(data.raw_dir) / data.test_file, settings=settings
    )
    return torch.stack([dataset[index][0] for index in range(count)])


def check_onnx(onnx_path, model, images, batch_sizes=(1, 4, 8)):
    """проверяет onnx и сравнивает результат с pytorch"""
    import numpy as np
    import onnx
    import onnxruntime

    onnx.checker.check_model(str(onnx_path))
    session = onnxruntime.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )

    results = []
    for size in batch_sizes:
        batch = images[:size]
        with torch.no_grad():
            expected = model(batch).numpy()
        actual = session.run(["logits"], {"images": batch.numpy()})[0]
        results.append(
            {
                "batch": size,
                "allclose": bool(np.allclose(expected, actual, **TOLERANCE)),
                "same_top1": bool((expected.argmax(1) == actual.argmax(1)).all()),
                "max_diff": float(np.abs(expected - actual).max()),
            }
        )
    return results


def export_onnx(config, checkpoint_path=None, batch_size=1):
    """сохраняет модель в onnx"""
    production = config.production
    mode = config.model.mode
    num_classes = config.model.num_classes
    checkpoint = Path(checkpoint_path) if checkpoint_path else latest_checkpoint(mode)
    model = load_model(checkpoint)
    images = sample_images(config)

    output_dir = resolve_path(production.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / production.onnx_name
    size = config.data.image_size
    dummy = torch.zeros(batch_size, 3, size, size)

    torch.onnx.export(
        model.network,
        dummy,
        str(onnx_path),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=production.opset,
        do_constant_folding=True,
        dynamo=False,
    )

    metadata = {
        "alphabet": ALPHABET,
        "num_classes": num_classes,
        "image_size": size,
        "mean": list(config.data.mean),
        "std": list(config.data.std),
        "mode": mode,
        "checkpoint": str(checkpoint),
        "opset": production.opset,
        "input": "images: float32 [N, 3, {}, {}]".format(size, size),
        "output": f"logits: float32 [N, {num_classes}]",
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    result = {
        "onnx": str(onnx_path),
        "metadata": str(metadata_path),
        "checks": check_onnx(onnx_path, model, images),
    }
    print(result)
    return result
