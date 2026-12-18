# asl-recognition

Проект распознаёт буквы американского жестового языка (ASL) по картинке с рукой.
Учебная работа по курсу ML System Design.

## Как это работает

На вход подаётся картинка кисти. На выходе — буква и вероятность. Букв J и Z нет:
это жесты в движении, а не статичная поза.

- датасет Sign Language MNIST: 24 буквы, 27455 картинок для обучения и 7172 для
  проверки;
- картинка 28×28 в оттенках серого увеличивается до 224×224 и становится RGB;
- модель — ResNet18 с весами ImageNet;
- `baseline` учит только последний слой, `finetune` учит ещё и `layer4`;
- качество проверяется по accuracy и macro F1.

## Setup

Нужны Python 3.11, uv и Prettier для форматирования
файлов (`npm install -g prettier@3.1.0`).

```bash
git clone https://github.com/fffffakel/asl-recognition.git
cd asl-recognition
uv sync --locked
uv run pre-commit install
```

## Train

### Данные и DVC

CSV-файлы хранятся в DVC (Cloudflare R2), в Git их нет. Для доступа нужны ключи:

```bash
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
uv run asl download
```

Команда `asl download` проверяет файлы в `data/raw/` и, если их нет, сама делает
`dvc pull`. Можно скачать данные и напрямую: `uv run dvc pull`. Пример картинки и
чекпоинты тоже лежат в DVC:

```bash
uv run dvc pull data/examples.dvc
uv run dvc pull artifacts/checkpoints.dvc
```

Если доступа к DVC нет, скачайте датасет с Kaggle и положите
`sign_mnist_train.csv` и `sign_mnist_test.csv` в `data/raw/` (имена файлов
заданы в `configs/data/sign_mnist.yaml`). Другую папку можно задать в
`ASL_DATA_DIR`.

### Препроцессинг

Картинка 28×28 в оттенках серого переводится в RGB. При обучении применяется
случайная аугментация: поворот на ±15°, масштаб 0.9–1.1, сдвиг до 2 пикселей,
яркость 0.8–1.2 и отражение по горизонтали (по флагу). Затем картинка
увеличивается до 224×224, делится на 255, нормализуется по mean/std ImageNet и
переводится в CHW float32. При evaluate и инференсе аугментации нет. Параметры
лежат в `configs/data/sign_mnist.yaml`.

### Обучение и оценка

```bash
uv run asl train --model=baseline
uv run asl train --model=finetune
uv run asl evaluate --checkpoint=artifacts/checkpoints/finetune/<run_id>/best.ckpt
```

Все настройки лежат в `configs/`. Их можно менять прямо в команде:

```bash
uv run asl train --model=finetune training.max_epochs=2 training.learning_rate=0.0005
```

Каждый запуск сохраняет чекпоинт в свою папку
`artifacts/checkpoints/<mode>/<run_id>/best.ckpt`. Лучшая модель выбирается по
`val_accuracy`, а test используется только в `evaluate`.

## MLflow

Результаты обучения пишутся в MLflow. Сервер запускается отдельно:

```bash
uv run mlflow server --host 127.0.0.1 --port 8080 --backend-store-uri sqlite:///mlflow.db
```

Там видно метрики, конфиг, git-коммит и графики. Они же лежат в
`plots/<mode>/<run_id>/`.
Если сервер не запущен, обучение выдаст ошибку.

## Результаты

| Режим    | val accuracy | test accuracy | test macro F1 | Обучаемых параметров |
| -------- | ------------ | ------------- | ------------- | -------------------- |
| baseline | 0.7592       | 0.7131        | 0.7056        | 12 312               |
| finetune | **0.9902**   | **0.9808**    | **0.9785**    | 8 406 040            |

Для дальнейшей работы выбран `finetune`: он лучше на validation.

## Production preparation

```bash
uv run asl export --model=finetune
```

Без `checkpoint` берётся последний чекпоинт режима. Получаются
`artifacts/onnx/model.onnx` и `metadata.json`. Сразу проверяется, что ONNX читается
и его ответы совпадают с PyTorch. Модель тоже лежит в DVC:
`uv run dvc pull artifacts/onnx.dvc`.

## Infer

```bash
uv run asl infer --image=data/examples/hand.png --model=finetune
# G 0.9726
```

Принимаются PNG и JPEG с уже выделенной рукой, похожие на картинки из датасета.
Картинка обрабатывается так же, как при evaluate. На выходе — буква и
вероятность. Пример картинки лежит в DVC: `uv run dvc pull data/examples.dvc`.
Если модели нет на диске, она скачивается через DVC.

## Ограничения

- Модель не знает J и Z, не работает с видео и обычными фотографиями.

## Если что-то сломалось

- Ошибка про MLflow — сервер не запущен, команда в разделе «MLflow».
- `dvc pull` требует авторизацию — проверьте `AWS_ACCESS_KEY_ID` и
  `AWS_SECRET_ACCESS_KEY`.
- Первое обучение скачивает веса ResNet18 (~45 МБ).

## Стиль кода

```bash
uv run pre-commit run -a
```
