# asl-recognition

Распознавание статических букв американского жестового языка (ASL) по датасету
Sign Language MNIST. Учебный проект по курсу ML System Design.

## О проекте

На вход модель получает изображение кисти, на выходе — буква алфавита
`ABCDEFGHIKLMNOPQRSTUVWXY` и вероятность. В датасете нет букв J и Z: это
динамические жесты, для статических картинок они не определены.

- датасет: Sign Language MNIST, 27455 примеров train и 7172 test, 24 класса;
- вход модели: одна картинка 28×28 в градациях серого, приводится к 224×224 RGB;
- выход: 24 логита, затем softmax и буква;
- метрики: accuracy (micro) и macro F1, модель выбирается по validation;
- модели: ResNet18 с весами ImageNet; `baseline` обучает только последний слой,
  `finetune` — `layer4` и последний слой;
- стек: PyTorch Lightning, Hydra, DVC, MLflow, ONNX, uv.

Ссылки: [датасет](https://www.kaggle.com/datasets/datamunge/sign-language-mnist),
[PyTorch](https://pytorch.org/), [Lightning](https://lightning.ai/),
[Hydra](https://hydra.cc/), [DVC](https://dvc.org/),
[MLflow](https://mlflow.org/), [ONNX](https://onnx.ai/),
[uv](https://docs.astral.sh/uv/).

## Установка

Нужны Python 3.11, [uv](https://docs.astral.sh/uv/) и Node.js с Prettier
(`npm install -g prettier@3.1.0`).

```bash
git clone https://github.com/fffffakel/asl-recognition.git
cd asl-recognition
uv sync --locked
uv run python -c "import asl_recognition"
```

## Данные

Исходные CSV лежат под DVC в Cloudflare R2 (S3-совместимое хранилище), в Git
их нет:

- `sign_mnist_train.csv` — 27455 строк
- `sign_mnist_test.csv` — 7172 строки

Для доступа нужны ключи R2, их выдаёт владелец бакета:

```bash
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
uv run dvc pull
```

Файлы появятся в `data/raw/`. Пример изображения и веса модели тоже под DVC:

```bash
uv run dvc pull data/examples.dvc
uv run dvc pull artifacts/checkpoints.dvc
```

Если доступа к remote нет, скачайте датасет с Kaggle и положите оба CSV в
`data/raw/`. Тот же путь из кода — `asl_recognition.data.download.download_data()`.
Другая папка задаётся переменной `ASL_DATA_DIR`.

## Обучение

```bash
uv run asl download
uv run asl train --model=baseline
uv run asl train --model=finetune
uv run asl evaluate --checkpoint=artifacts/checkpoints/finetune/<run_id>/best.ckpt
```

Параметры лежат в `configs/`, группы `data`, `model`, `training`, `logging`,
`production`, `inference`. Любой параметр меняется override'ом, без правки кода:

```bash
uv run asl train --model=finetune training.max_epochs=2 training.learning_rate=0.0005
```

Каждый запуск пишет в свою папку `artifacts/checkpoints/<mode>/<run_id>/best.ckpt`,
поэтому старые чекпоинты не теряются, а путь совпадает с run id в MLflow.
Выбор модели идёт по `val_accuracy`, официальный test — только в `evaluate`.
Данные берутся из `data/raw` или из `ASL_DATA_DIR`.

## Логирование

Эксперименты пишутся в MLflow, сервер запускается отдельно:

```bash
uv run mlflow server --host 127.0.0.1 --port 8080 --backend-store-uri sqlite:///mlflow.db
```

Адрес берётся из `configs/logging/mlflow.yaml`. Если сервер не отвечает, `asl train`
завершается ошибкой и не подменяет remote лог локальным хранилищем.

В UI видны метрики по эпохам, параметры конфига, git-коммит, признак изменённого
дерева и три графика: `loss`, `accuracy`, `macro f1`. Графики и `metrics.csv`
лежат в `plots/<mode>/<run_id>/` и хранятся в Git. Оценка на test пишется в
отдельный run и не смешивается с валидацией.

## Результаты

| Режим    | val accuracy | test accuracy | test macro F1 | Обучение | Обучаемых параметров |
| -------- | ------------ | ------------- | ------------- | -------- | -------------------- |
| baseline | 0.7592       | 0.7131        | 0.7056        | 72 мин   | 12 312               |
| finetune | **0.9902**   | **0.9808**    | **0.9785**    | 77 мин   | 8 406 040            |

Для дальнейших этапов выбран finetune: он лучше по validation, test показан только
для отчёта. Подробности — `plots/comparison.md`.

## Подготовка к продакшену

```bash
uv run asl export --model=finetune
uv run asl export --model=baseline checkpoint=artifacts/checkpoints/baseline/<run_id>/best.ckpt
```

Без `checkpoint` берётся самый свежий чекпоинт режима. Результат —
`artifacts/onnx/model.onnx` и `metadata.json` рядом с ним (алфавит, размер входа,
mean/std, режим, исходный чекпоинт, opset). Сразу после экспорта проверяются
`onnx.checker` и совпадение logits с PyTorch на реальных примерах для батчей
1, 4 и 8 (допуск atol=1e-4, rtol=1e-3). Артефакт версионируется DVC:
`uv run dvc pull artifacts/onnx.dvc`.

## Инференс

```bash
uv run asl infer --image=data/examples/hand.png --model=finetune
# G 0.9726
```

Принимаются PNG и JPEG с уже выделенной рукой в условиях, близких к датасету.
Картинка обрабатывается тем же препроцессингом, что при оценке. Инференс не
импортирует torch и lightning — только numpy, Pillow и ONNX Runtime. Если модели
нет на диске, она подтягивается DVC.

## Ограничения

- В датасете есть точные дубликаты: 256 картинок совпадают между train и test и
  256 между train и val, поэтому метрики завышены относительно новых данных.
- Модель не знает J и Z и не работает с видео и произвольными сценами.
- Обучение шло на CPU: 72 минуты baseline и 77 минут finetune.
- Domain shift: фотографии с другим фоном, освещением и масштабом руки могут
  распознаваться хуже, чем примеры из датасета.

## Если что-то не работает

- `MLflow недоступен по http://127.0.0.1:8080` — сервер не запущен, команда в
  разделе «Логирование», запускать нужно в отдельном терминале.
- `dvc pull` не проходит авторизацию — не заданы `AWS_ACCESS_KEY_ID` и
  `AWS_SECRET_ACCESS_KEY` для R2.
- Первый запуск обучения качает веса ResNet18 (~45 МБ) с download.pytorch.org.
- `num_workers > 0` на Windows подвешивает завершение процесса, используйте 0.

## Стиль кода

```bash
uv run pre-commit install
uv run pre-commit run -a
```

black и isort настроены на 88 символов, flake8 на ту же длину, Prettier
форматирует YAML, Markdown и JSON.
