# Interview Copilot — Architecture and Implementation Plan

## 1. Technology Stack

- **Language:** Python 3.14
- **Audio capture:** PipeWire (`pw-record`)
- **Audio processing:** NumPy
- **Voice Activity Detection:** Silero VAD
- **Speech-to-text:** whisper.cpp
- **Transcription model:** `base.en` initially, benchmark `small.en`
- **LLM runtime:** Ollama
- **LLM model:** Existing `qwen3:8b`
- **LLM integration:** Ollama local HTTP API
- **Async orchestration:** asyncio
- **Testing:** pytest

### Hardware constraints

- CPU: AMD Ryzen 7 5800H
- GPU: NVIDIA RTX 3070 Laptop, 8 GB VRAM
- RAM: 14 GB

Initial resource allocation:
- Qwen3 8B through Ollama, using GPU where possible.
- Whisper on CPU.
- Silero VAD on CPU.
- Keep Qwen loaded between requests.
- Start with a modest context length (4096), then benchmark.

The application must work fully locally after dependencies and models are installed.

## 2. Architecture

A single modular asynchronous Python application. Ollama runs as a separate local process.

### Components

1. **AudioCapture** — captures system audio through the PipeWire monitor source. Never uses the microphone.
2. **VAD** — detects speech segments using Silero VAD.
3. **Transcriber** — converts speech into timestamped text using whisper.cpp.
4. **ConversationManager** — splits transcripts into sentences and maintains bounded chronological conversation history.
5. **AnswerGenerator** — submits each new sentence, candidate profile and recent conversation context to Ollama, which decides whether an interview answer is warranted.
6. **OllamaClient** — communicates with the local Ollama API, streams generated answers and handles inference errors.
7. **TerminalOutput** — displays completed sentences, generated answers and application status.
8. **Application** — manages lifecycle, asynchronous tasks, bounded queues and graceful shutdown.

### Data flow

```text
System Audio
     |
     v
AudioCapture
     |
     v
Bounded Audio Queue
     |
     v
Silero VAD
     |
     v
Speech Segments
     |
     v
Whisper.cpp
     |
     v
Transcripts
     |
     v
ConversationManager
     |
     v
Completed Sentences + Conversation History
     |
     v
AnswerGenerator
     |
     v
OllamaClient
     |
     v
Ollama (qwen3:8b)
     |
     v
TerminalOutput
```

ConversationManager supplies relevant conversation history to AnswerGenerator.

### Architectural constraints

- Audio capture must never wait for transcription or LLM inference.
- Use bounded queues between processing stages.
- Preserve chronological ordering.
- Avoid unnecessary shared mutable state.
- Keep components independent and loosely coupled.
- Keep LLM integration isolated behind OllamaClient.
- Do not introduce microservices, message brokers, databases or unnecessary infrastructure.
- Never fall back to microphone capture.

## 3. Project Structure

```text
project/
├── src/
│   └── interview_copilot/
│       ├── main.py
│       ├── config.py
│       ├── application.py
│       ├── models/
│       │   └── schemas.py
│       ├── audio/
│       │   ├── capture.py
│       │   └── vad.py
│       ├── transcription/
│       │   └── whisper.py
│       ├── conversation/
│       │   ├── manager.py
│       │   └── question_detector.py
│       ├── llm/
│       │   ├── client.py
│       │   ├── prompts.py
│       │   └── generator.py
│       └── terminal/
│           └── output.py
├── tests/
├── models/
├── scripts/
├── .env.example
├── pyproject.toml
└── README.md
```

Do not create all files at the beginning. Add them as implementation reaches each component.

## 4. Sequential Implementation Plan

### Phase 1 — Project Initialization

1. Initialize Python project and directory structure.
2. Configure dependencies, pytest, linting, formatting and type checking.
3. Implement application configuration.
4. Implement logging.
5. Create application entry point.
6. Add startup configuration validation.

**Result:** Runnable application skeleton.

### Phase 2 — LLM Integration

1. Verify Ollama is installed and running.
2. Verify the existing `qwen3:8b` model is available.
3. Test inference through Ollama's local HTTP API.
4. Implement OllamaClient using `/api/chat`.
5. Support streaming responses.
6. Implement connection handling, timeouts and errors.
7. Configure context length and generation parameters.
8. Benchmark inference latency and GPU utilization.

**Result:** Python application can generate answers using the existing local Qwen3 model.

### Phase 3 — Basic Answer Generation

1. Implement the system prompt.
2. Configure the candidate profile.
3. Implement prompt construction.
4. Configure response length and generation parameters.
5. Prevent the model from inventing candidate experience.
6. Test answer relevance, accuracy and latency.

**Result:** Given a question, the application generates a relevant interview answer.

### Phase 4 — System Audio Capture

1. Identify available PipeWire monitor sources.
2. Implement system audio capture.
3. Capture mono PCM audio at 16 kHz.
4. Implement continuous chunking and buffering.
5. Handle device selection and capture failures.
6. Verify that only system audio is captured.

**Result:** Application continuously captures system audio.

### Phase 5 — Voice Activity Detection

1. Integrate Silero VAD.
2. Process audio chunks.
3. Detect speech start and end.
4. Configure thresholds and silence duration.
5. Preserve audio across chunk boundaries.
6. Test pauses, short speech and continuous speech.

**Result:** Application extracts speech segments from continuous audio.

### Phase 6 — Speech Transcription

1. Install and configure whisper.cpp.
2. Download the `base.en` model.
3. Implement the Python transcription interface.
4. Transcribe VAD speech segments.
5. Preserve timestamps and segment ordering.
6. Handle transcription errors and empty results.
7. Benchmark `small.en` as an alternative.
8. Implement basic duplicate segment handling.

**Result:** Speech segments become timestamped transcripts.

### Phase 7 — Connect Audio Pipeline

1. Connect AudioCapture to VAD.
2. Connect VAD to Transcriber.
3. Implement asynchronous processing.
4. Add bounded queues between components.
5. Ensure audio capture never blocks on transcription.
6. Display transcripts temporarily in the terminal.

**Result:** Working real-time audio-to-text pipeline.

### Phase 8 — Conversation Management

1. Process incoming timestamped transcripts.
2. Split transcript text into sentences using language-neutral punctuation.
3. Join sentence fragments across transcript segments.
4. Handle common abbreviations and decimal points without splitting sentences.
5. Preserve chronological sentence history with bounded entry and character limits.
6. Flush incomplete sentence fragments on pauses and capture shutdown.
7. Report sentence boundaries during capture without attempting question detection.

**Result:** Application segments recognized speech into sentences and maintains
bounded in-memory sentence history. Question identification is not attempted.

### Phase 9 — Connect Sentence Detection to LLM

1. Connect each completed sentence to AnswerGenerator without local question detection.
2. Pass the candidate profile and bounded recent conversation history.
3. Let Ollama decide whether the sentence or a follow-up warrants an answer; suppress the explicit no-answer response.
4. Generate answers through Ollama while keeping capture and transcription responsive.
5. Use a bounded sequential answer queue and drop its oldest pending sentence when full.
6. Prevent duplicate inference for the same timestamped sentence event while preserving repeated speech at different times.
7. Handle cancellation, timeouts, generation failures and graceful shutdown.

**Result:** Each completed sentence is evaluated by Ollama with context; interview answers are generated when warranted without local question detection.

### Phase 10 — Terminal Interface

1. Display completed sentences and generated answers.
2. Stream generated answers as they arrive.
3. Format output for readability.
4. Display application status and errors.
5. Avoid flooding the terminal with partial transcripts.

**Result:** Usable terminal-based interview copilot.

### Phase 11 — Full Pipeline Integration

1. Connect all components.
2. Implement application lifecycle management.
3. Manage background tasks and subprocesses.
4. Implement graceful shutdown.
5. Handle component failures and recovery.
6. Verify bounded queues and backpressure.
7. Verify audio capture continues during LLM inference.

**Result:** Complete end-to-end application.

### Phase 12 — Testing and Optimization

1. Test with recorded interview audio.
2. Test different speech patterns, pauses and interruptions.
3. Test multi-part questions and follow-ups.
4. Measure latency at every pipeline stage.
5. Measure end-to-end response latency.
6. Monitor CPU, RAM and VRAM consumption.
7. Optimize audio chunk size and VAD thresholds.
8. Tune Whisper and Ollama settings.
9. Test long-running stability.

**Result:** Stable, optimized local interview copilot.

## 5. Implementation Rules

- Follow the architecture and implementation order above.
- Do not implement future phases prematurely.
- Keep components modular and loosely coupled.
- Use typed data structures between components.
- Use bounded queues and asynchronous processing.
- Keep all inference and audio processing local.
- Do not introduce unnecessary dependencies or infrastructure.
- Benchmark performance before optimizing.
- Use the existing Ollama installation and `qwen3:8b` model. 