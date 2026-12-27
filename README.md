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

On a PipeWire system, capture system audio continuously without using a
microphone:

```bash
interview-copilot --capture
```

Capture requires the `pw-cli` and `pw-record` utilities and an available
PipeWire output sink. The output's monitor is captured directly; a separate
`.monitor` source node is not required. If exactly one output is available it
is selected automatically; set `AUDIO_SOURCE` to the exact output node name
when there are multiple outputs. The application fails rather than falling
back to a microphone or other audio input.

Set `APP_LOG_LEVEL` to `DEBUG`, `INFO` (the default), `WARNING`, `ERROR`, or
`CRITICAL` to adjust logging.

Set `CANDIDATE_PROFILE_PATH` to an external UTF-8 text file with candidate facts
to personalize technical answers. This setting is optional; without a profile,
the application does not make candidate-specific claims. A configured profile
file must exist, be readable, and fit the available prompt budget. Keep personal
profile data outside the repository.
Questions about personal work experience receive a brief out-of-scope notice;
the application does not generate experience answers.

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

Run the live response-policy and latency check against the configured Ollama
model with `RUN_OLLAMA_INTEGRATION_TESTS=1 pytest -q tests/test_ollama_integration.py`.
It requires the local server and model; each generated response must complete
within 30 seconds.