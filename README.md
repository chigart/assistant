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

Running without a question verifies that Ollama and the configured model are
available. Pass a question to stream a generated answer:

```bash
interview-copilot "How would you debug a production issue?"
```

Set `APP_LOG_LEVEL` to `DEBUG`, `INFO` (the default), `WARNING`, `ERROR`, or
`CRITICAL` to adjust logging.

The LLM client uses a local Ollama server at `http://127.0.0.1:11434` and the
`qwen3:8b` model by default. Set `OLLAMA_BASE_URL`, `OLLAMA_MODEL`,
`OLLAMA_TIMEOUT_SECONDS`, `OLLAMA_NUM_CTX`, `OLLAMA_NUM_PREDICT`,
`OLLAMA_TEMPERATURE`, `OLLAMA_TOP_P`, or `OLLAMA_THINK` in the environment to
override its settings. Thinking is disabled by default for direct answer
generation. The Ollama URL must resolve to a loopback address.

## Checks

```bash
pytest
ruff check .
ruff format --check .
mypy
```