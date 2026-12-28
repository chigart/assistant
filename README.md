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

`--capture` runs Silero VAD and whisper.cpp on captured audio. It logs detected
speech segment timings and displays timestamped completed sentences without
repeating raw transcript text. Generated answers stream to the terminal as
they arrive; capture status and errors are reported separately from answer
output. Recognized text is split into sentences using shared punctuation
boundaries (including Russian text). Each completed sentence is sent to the
configured local Ollama model with recent conversation history and the
optional candidate profile; the model decides whether an answer is warranted.
There is no local question detector. Sentence history is bounded and kept in
memory only. Capture requires
`SILERO_VAD_MODEL_PATH`, `WHISPER_BASE_MODEL_PATH`, and an available configured
Ollama model. Audio stays local to VAD and transcription; only sentence text,
conversation context, and the optional profile are sent to Ollama.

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

The live capture pipeline uses the local `whisper-cli` executable and does not
download binaries or models automatically. Build whisper.cpp and download
models matching the audio language. English models use the `.en` suffix;
multilingual models do not:

```bash
git clone https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp
cmake -B build
cmake --build build -j --config Release
# English-only models:
sh ./models/download-ggml-model.sh base.en
sh ./models/download-ggml-model.sh small.en
# Multilingual models, including Russian:
sh ./models/download-ggml-model.sh base
sh ./models/download-ggml-model.sh small
```

Set `WHISPER_CPP_EXECUTABLE`, `WHISPER_BASE_MODEL_PATH`, and `WHISPER_LANGUAGE`
in `.env`. The language defaults to `en`; for Russian set `WHISPER_LANGUAGE=ru`
and use a multilingual model such as `ggml-base.bin`, not `ggml-base.en.bin`.
An English-only `.en` model is rejected when another language is selected.
`WHISPER_SMALL_MODEL_PATH` is only needed for the optional model benchmark and
should also point to a model matching the selected language.
`WHISPER_TIMEOUT_SECONDS` sets the per-segment process timeout. Transcription
expects uncompressed 16 kHz mono 16-bit PCM audio; temporary WAV and JSON files
are removed after each run.

Transcription runs sequentially in the background with a bounded queue of up
to 10 pending speech segments. If transcription falls behind, the oldest
pending segments are dropped to favor current audio. The capture PCM queue is
also bounded and drops its oldest chunks when its consumer falls behind.

Compare the configured base and small models on the same WAV file with the
opt-in benchmark:

```bash
interview-copilot-benchmark-transcriber path/to/16khz-mono.wav
```

The benchmark prints both model names, elapsed times, and timestamped
transcripts to stdout. The same `WHISPER_LANGUAGE` setting is applied to both
models.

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