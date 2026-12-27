# Interview Copilot

## Setup

Requires Python 3.14 or newer.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
```

Edit `.env` with local settings. It is loaded from the working directory;
variables exported in the shell take precedence.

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

`--capture` also runs Silero VAD on the captured chunks and logs completed
segment start, end, and duration. It requires `SILERO_VAD_MODEL_PATH`; segment
audio is not saved or transcribed.

The audio VAD component uses Silero's ONNX model with ONNX Runtime on CPU.
Download the model from the
[official Silero VAD repository](https://github.com/snakers4/silero-vad), then
set `SILERO_VAD_MODEL_PATH` to its local path. Model files are not downloaded
automatically. `SILERO_VAD_THRESHOLD`, `SILERO_VAD_MIN_SPEECH_MS`,
`SILERO_VAD_MIN_SILENCE_MS`, `SILERO_VAD_SPEECH_PAD_MS`, and
`SILERO_VAD_MAX_SEGMENT_MS` configure detection and segment bounds.

To check that the model loads and processes audio, export its path and run:

```bash
interview-copilot --check-vad
```

This runs a one-second silence check without opening PipeWire or contacting
Ollama. It verifies model loading and inference, not speech-detection quality.
Set `SILERO_VAD_MODEL_PATH` in `.env` to the actual local `.onnx` file before
running the check.

## Speech transcription

Phase 6 provides a standalone whisper.cpp transcriber for VAD speech segments.
It uses the local `whisper-cli` executable and does not download binaries or
models automatically. Build whisper.cpp and download its English models:

```bash
git clone https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp
cmake -B build
cmake --build build -j --config Release
sh ./models/download-ggml-model.sh base.en
sh ./models/download-ggml-model.sh small.en
```

Set `WHISPER_CPP_EXECUTABLE`, `WHISPER_BASE_MODEL_PATH`, and
`WHISPER_SMALL_MODEL_PATH` in `.env` to the CLI and local model paths.
`WHISPER_TIMEOUT_SECONDS` sets the per-segment process timeout. Transcription
expects uncompressed 16 kHz mono 16-bit PCM audio; temporary WAV and JSON files
are removed after each run.

Compare `base.en` and `small.en` on the same WAV file with the opt-in benchmark:

```bash
interview-copilot-benchmark-transcriber path/to/16khz-mono.wav
```

The benchmark prints both elapsed times and timestamped transcripts to stdout.
The live capture/VAD pipeline is not connected to transcription yet.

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