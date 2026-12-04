# asl-recognition

American Sign Language recognition using ResNet18 and MLOps tools. Course project for ML System Design.

## Requirements

- Python 3.11
- [uv](https://docs.astral.sh/uv/)
- Node.js with Prettier for Markdown, YAML and JSON formatting: `npm install -g prettier@3.1.0`

## Setup

```bash
git clone https://github.com/fffffakel/asl-recognition.git
cd asl-recognition
uv sync --locked
```

Check that the package is importable:

```bash
uv run python -c "import asl_recognition"
```

## Data

The pipeline reads the original Kaggle CSV files, they are not stored in Git:

- `sign_mnist_train.csv` — 27455 rows
- `sign_mnist_test.csv` — 7172 rows

Put both files into one directory and point the code to it with `ASL_DATA_DIR`
(the default is `./data`):

```bash
export ASL_DATA_DIR=/path/to/csv
```

## Tests

```bash
uv run pytest tests/test_data.py -m "not integration"
ASL_DATA_DIR=/path/to/csv uv run pytest tests/test_data.py -m integration
```

## Code style

Formatting and linting are handled by pre-commit:

```bash
uv run pre-commit install
uv run pre-commit run -a
```

Black and isort use line length 88, flake8 is configured with the same limit,
Prettier formats YAML, Markdown and JSON files.
