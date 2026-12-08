"""логирование эксперимента: git и графики"""

import subprocess
import time
import urllib.request
from pathlib import Path

import lightning as L
import matplotlib
import numpy as np

matplotlib.use("Agg")


def pyplot():
    """pyplot импортируется после выбора backend"""
    from matplotlib import pyplot

    return pyplot


def ensure_server(tracking_uri):
    """понятная ошибка, если mlflow не запущен"""
    try:
        with urllib.request.urlopen(f"{tracking_uri}/health", timeout=3):
            return
    except OSError as error:
        raise RuntimeError(
            f"MLflow недоступен по {tracking_uri}. Запустите: "
            "uv run mlflow server --host 127.0.0.1 --port 8080"
        ) from error


def git_info():
    """хэш коммита и признак грязного дерева"""
    try:
        command = ["git", "rev-parse", "HEAD"]
        commit = subprocess.run(command, capture_output=True, text=True, check=True)
        command = ["git", "status", "--porcelain"]
        status = subprocess.run(command, capture_output=True, text=True, check=True)
        return commit.stdout.strip(), bool(status.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


class EpochProgress(L.Callback):
    """печатает строку после каждой эпохи

    проще, чем rich-бар: строка без служебных символов попадает и в консоль,
    и в файл лога
    """

    def __init__(self, epochs):
        self.epochs = epochs
        self.started = time.perf_counter()

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        done = trainer.current_epoch + 1
        spent = time.perf_counter() - self.started
        left = spent / done * (self.epochs - done)
        print(
            f"epoch {done}/{self.epochs} "
            f"train loss {float(metrics.get('train_loss', 'nan')):.4f} "
            f"acc {float(metrics.get('train_accuracy', 'nan')):.4f} | "
            f"val loss {float(metrics.get('val_loss', 'nan')):.4f} "
            f"acc {float(metrics.get('val_accuracy', 'nan')):.4f} "
            f"f1 {float(metrics.get('val_f1', 'nan')):.4f} | "
            f"{spent / 60:.1f} мин, осталось ~{left / 60:.1f} мин",
            flush=True,
        )


class MetricsHistory(L.Callback):
    """копирует метрики по эпохам"""

    def __init__(self):
        self.history = []

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        row = {"epoch": trainer.current_epoch + 1}
        for stage in ("train", "val"):
            for metric in ("loss", "accuracy", "f1"):
                key = f"{stage}_{metric}"
                row[key] = float(metrics.get(key, "nan"))
        self.history.append(row)


def save_plots(history, directory):
    """loss.png, accuracy.png, macro_f1.png и metrics.csv"""
    if not history:
        raise RuntimeError("нет метрик, графики не построить")
    plt = pyplot()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    epochs = [row["epoch"] for row in history]
    paths = []
    for metric, filename in (
        ("loss", "loss.png"),
        ("accuracy", "accuracy.png"),
        ("f1", "macro_f1.png"),
    ):
        figure, axes = plt.subplots()
        axes.plot(epochs, [row[f"train_{metric}"] for row in history], label="train")
        axes.plot(epochs, [row[f"val_{metric}"] for row in history], label="val")
        axes.set(xlabel="epoch", ylabel=metric, title=metric)
        axes.legend()
        figure.savefig(directory / filename)
        plt.close(figure)
        paths.append(directory / filename)

    keys = list(history[0])
    lines = [",".join(keys)]
    lines += [",".join(str(row[key]) for key in keys) for row in history]
    csv_path = directory / "metrics.csv"
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return paths + [csv_path]


def save_confusion(matrix, path):
    """картинка матрицы ошибок"""
    plt = pyplot()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(8, 7))
    axes.imshow(np.asarray(matrix), cmap="Blues")
    axes.set(xlabel="predicted", ylabel="true", title="confusion matrix")
    figure.savefig(path)
    plt.close(figure)
    return path
