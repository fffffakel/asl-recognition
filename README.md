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

Нужны два исходных CSV из Kaggle, в Git они не лежат:

- `sign_mnist_train.csv` — 27455 строк
- `sign_mnist_test.csv` — 7172 строки

Сложите оба файла в одну папку и укажите её через `ASL_DATA_DIR`
(по умолчанию берётся `./data`):

```bash
export ASL_DATA_DIR=/путь/к/папке
```

## Тесты

```bash
uv run pytest tests/test_data.py -m "not integration"
ASL_DATA_DIR=/путь/к/папке uv run pytest tests/test_data.py -m integration
```

Тест с пометкой `integration` читает настоящие CSV, поэтому запускается отдельно.

## Стиль кода

Проверки висят на pre-commit:

```bash
uv run pre-commit install
uv run pre-commit run -a
```

black и isort настроены на 88 символов, flake8 на ту же длину, Prettier
форматирует YAML, Markdown и JSON.
