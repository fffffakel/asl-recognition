"""CLI проекта"""

import fire

from asl_recognition.config import compose_config


def download(*overrides):
    """кладёт данные в raw_dir, при необходимости делает dvc pull"""
    from asl_recognition.config import resolve_data_dir
    from asl_recognition.data.download import download_data

    config = compose_config(list(overrides))
    path = download_data(resolve_data_dir(config.data.raw_dir))
    print(path)
    return str(path)


def train(model="baseline", *overrides):
    """обучает модель, режим: baseline или finetune"""
    from asl_recognition.training.train import train as run_train

    config = compose_config([f"model={model}", *overrides])
    return run_train(config)


def evaluate(checkpoint, run_id=None, *overrides):
    """считает accuracy, f1 и матрицу ошибок на test"""
    from asl_recognition.training.evaluate import evaluate as run_evaluate

    config = compose_config(list(overrides))
    return run_evaluate(config, checkpoint, run_id)


def export(model="finetune", checkpoint=None, *overrides):
    """экспортирует чекпоинт в onnx"""
    from asl_recognition.production.export_onnx import export_onnx

    config = compose_config([f"model={model}", *overrides])
    return export_onnx(config, checkpoint)


def infer(image, model="finetune", *overrides):
    """буква и вероятность для изображения"""
    from asl_recognition.inference.predict import predict

    config = compose_config([f"model={model}", *overrides])
    letter, probability = predict(image, config)
    print(f"{letter} {probability:.4f}")
    return {"letter": letter, "probability": probability}


def main():
    """точка входа консольной команды asl"""
    fire.Fire(
        {
            "download": download,
            "train": train,
            "evaluate": evaluate,
            "export": export,
            "infer": infer,
        }
    )
