# Interview Copilot

## Requirements

- Python 3.14 or newer.
- Local Ollama with the configured model (`qwen3:8b` by default) for answers.
- For `--capture` and `--transcribe`: PipeWire (`pw-cli` and `pw-record`), a Silero VAD ONNX
  model, and whisper.cpp's `whisper-cli` with a local Whisper model.

## Install

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp .env.example .env
```

In `.env`, set `SILERO_VAD_MODEL_PATH` and `WHISPER_BASE_MODEL_PATH` to the
local model files. The default Whisper language is English; for other
languages, set `WHISPER_LANGUAGE` and use a matching multilingual model.
Download the Silero ONNX model from
[silero-vad](https://github.com/snakers4/silero-vad).

Set `WHISPER_CPP_EXECUTABLE` if `whisper-cli` is not on `PATH`. For a
multilingual Whisper model, download `base` instead of `base.en` and set
`WHISPER_LANGUAGE` to the audio language.

Build whisper.cpp and download a model:

```bash
git clone https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp
cmake -B build
cmake --build build -j --config Release
sh ./models/download-ggml-model.sh base.en
```

Start Ollama in a separate terminal and install the default model:

```bash
ollama serve
ollama pull qwen3:8b
```

## Run

```bash
interview-copilot
interview-copilot "How would you debug a production issue?"
interview-copilot --capture
interview-copilot --transcribe
```

Capture mode displays only question-answer pairs with generated answers.
Transcribe mode prints all recognized speech without generating answers.

Set `AUDIO_SOURCE` in `.env` if more than one PipeWire output is available.
Check the configured VAD model with:

```bash
interview-copilot --check-vad
```
