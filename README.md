# asl-recognition

Распознавание статических букв американского жестового языка (ASL) по датасету
Sign Language MNIST. Учебный проект по курсу ML System Design.

## Что нужно

- Python 3.11
- [uv](https://docs.astral.sh/uv/)
- Node.js с Prettier: `npm install -g prettier@3.1.0`

## Установка

```bash
git clone https://github.com/fffffakel/asl-recognition.git
cd asl-recognition
uv sync --locked
```

Проверка, что пакет импортируется:

```bash
uv run python -c "import asl_recognition"
```

## Данные

Исходные CSV лежат под DVC в Cloudflare R2 (S3-совместимое хранилище), в Git
их нет:

- `sign_mnist_train.csv` — 27455 строк
- `sign_mnist_test.csv` — 7172 строки

Для доступа нужны ключи R2, их выдаёт владелец бакета. Проще всего задать их
переменными окружения, DVC подхватит сам:

```bash
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
```

Забрать данные:

```bash
uv run dvc pull
```

Файлы появятся в `data/raw/`. Если доступа к remote нет, скачайте датасет
с Kaggle и положите оба CSV в `data/raw/`. Тот же результат из кода:

```python
from asl_recognition.data.download import download_data

download_data()
```

Другая папка с данными задаётся переменной `ASL_DATA_DIR`:

```bash
export ASL_DATA_DIR=/путь/к/папке
```

## Команды

CLI ставится вместе с пакетом:

```bash
uv run asl --help
uv run asl download
uv run asl train --model=baseline
uv run asl train --model=finetune
uv run asl evaluate --checkpoint=artifacts/checkpoints/baseline/<run_id>/best.ckpt
```

Параметры лежат в `configs/`: группы `data`, `model`, `training`, `logging`.
Любой параметр меняется override'ом, без правки кода:

```bash
uv run asl train --model=finetune training.max_epochs=2 training.learning_rate=0.0005
```

Каждый запуск пишет в свою папку `artifacts/checkpoints/<mode>/<run_id>/best.ckpt`,
поэтому старые чекпоинты не теряются, а путь совпадает с run id в MLflow.
Выбор модели идёт по `val_accuracy`, официальный test — только в `evaluate`.

Данные берутся из `data/raw` или из `ASL_DATA_DIR`, если переменная задана;
относительный `raw_dir` в конфиге считается от корня проекта.

## Логирование

Эксперименты пишутся в MLflow, сервер запускается отдельно:

```bash
uv run mlflow server --host 127.0.0.1 --port 8080 --backend-store-uri sqlite:///mlflow.db
```

Адрес берётся из `configs/logging/mlflow.yaml`. Если сервер не отвечает, `asl train`
завершается ошибкой и не подменяет remote лог локальным хранилищем.

После обучения в UI видны метрики по эпохам, параметры конфига, git-коммит,
признак изменённого дерева и три графика: `loss`, `accuracy`, `macro f1`.
Графики и `metrics.csv` лежат в `plots/<mode>/<run_id>/` и хранятся в Git.

Оценка на test пишется в отдельный run и не смешивается с валидацией.

## Результаты

| Режим    | val accuracy | test accuracy | test macro F1 | Обучение | Обучаемых параметров |
| -------- | ------------ | ------------- | ------------- | -------- | -------------------- |
| baseline | 0.7592       | 0.7131        | 0.7056        | 72 мин   | 12 312               |
| finetune | **0.9902**   | **0.9808**    | **0.9785**    | 77 мин   | 8 406 040            |

Для следующих этапов выбран finetune: он лучше по validation, test показан только
в отчёте. Подробности и оговорки про дубликаты в датасете — `plots/comparison.md`.

Чекпоинты версионируются DVC, получить их: `uv run dvc pull artifacts/checkpoints.dvc`.

### Экспорт в ONNX

```bash
uv run asl export --model=finetune
uv run asl export --model=baseline checkpoint=artifacts/checkpoints/baseline/<run_id>/best.ckpt
```

Без `checkpoint` берётся самый свежий чекпоинт режима. Результат —
`artifacts/onnx/model.onnx` и `metadata.json` рядом с ним (алфавит, размер входа,
mean/std, режим, исходный чекпоинт, opset). После экспорта сразу проверяются
`onnx.checker` и совпадение logits с PyTorch на реальных примерах для батчей
1, 4 и 8 (допуск atol=1e-4, rtol=1e-3). Артефакт версионируется DVC:
`uv run dvc pull artifacts/onnx.dvc`.

## Инференс

```bash
uv run asl infer --image=data/examples/hand.png --model=finetune
# G 0.9726
```

Пример изображения лежит в `data/examples/hand.png` под DVC. Принимаются PNG и
JPEG с уже выделенной рукой в условиях, близких к датасету. Модель не знает J и Z
(их нет в датасете) и не работает с видео и произвольными сценами.

Картинка обрабатывается тем же препроцессингом, что при оценке. Инференс не
импортирует torch и lightning — только numpy, Pillow и ONNX Runtime. Если модели
нет на диске, она подтягивается DVC.

## Стиль кода

Проверки висят на pre-commit:

```bash
uv run pre-commit install
uv run pre-commit run -a
```

black и isort настроены на 88 символов, flake8 на ту же длину, Prettier
форматирует YAML, Markdown и JSON.
