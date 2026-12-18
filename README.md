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

## Установка

Нужны Python 3.11, [uv](https://docs.astral.sh/uv/) и Prettier для форматирования
файлов (`npm install -g prettier@3.1.0`).

```bash
git clone https://github.com/fffffakel/asl-recognition.git
cd asl-recognition
uv sync --locked
```

## Данные

CSV-файлы не хранятся в Git, их скачивает DVC. Для доступа нужны ключи R2:

```bash
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
uv run dvc pull
```

Файлы появятся в `data/raw/`. Так же можно скачать пример картинки и чекпоинты:

```bash
uv run dvc pull data/examples.dvc
uv run dvc pull artifacts/checkpoints.dvc
```

Если доступа к DVC нет, скачайте датасет с Kaggle и положите оба CSV в
`data/raw/`.

## Обучение

```bash
uv run asl download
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

Там видно метрики, конфиг, git-коммит и графики. Они же лежат в `plots/<mode>/<run_id>/`.
Если сервер не запущен, обучение выдаст ошибку.

## Результаты

| Режим    | val accuracy | test accuracy | test macro F1 | Время  | Обучаемых параметров |
| -------- | ------------ | ------------- | ------------- | ------ | -------------------- |
| baseline | 0.7592       | 0.7131        | 0.7056        | 72 мин | 12 312               |
| finetune | **0.9902**   | **0.9808**    | **0.9785**    | 77 мин | 8 406 040            |

Для дальнейшей работы выбран `finetune`: он лучше на validation.

## Экспорт в ONNX

```bash
uv run asl export --model=finetune
```

Без `checkpoint` берётся последний чекпоинт режима. Получаются
`artifacts/onnx/model.onnx` и `metadata.json`. Сразу проверяется, что ONNX
читается и его ответы совпадают с PyTorch. Модель тоже лежит в DVC:
`uv run dvc pull artifacts/onnx.dvc`.

## Предсказание

```bash
uv run asl infer --image=data/examples/hand.png --model=finetune
# G 0.9726
```

## Ограничения

- Модель не знает J и Z, не работает с видео и обычными фотографиями.

## Если что-то сломалось

- Ошибка про MLflow — сервер не запущен, команда в разделе «MLflow».
- `dvc pull` требует авторизацию — проверьте `AWS_ACCESS_KEY_ID` и
  `AWS_SECRET_ACCESS_KEY`.
- Первое обучение скачивает веса ResNet18 (~45 МБ).

## Стиль кода

```bash
uv run pre-commit install
uv run pre-commit run -a
```
