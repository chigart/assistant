# Interview Copilot

## Setup

Requires Python 3.14 or newer.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run

```bash
interview-copilot
```

Set `APP_LOG_LEVEL` to `DEBUG`, `INFO` (the default), `WARNING`, `ERROR`, or
`CRITICAL` to adjust logging.

## Checks

```bash
pytest
ruff check .
ruff format --check .
mypy
```