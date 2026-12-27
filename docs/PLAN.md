# Architecture and Technology Stack

## 1. Project Overview

Build a fully local, real-time interview copilot for Linux.

The application captures system audio, transcribes interviewer speech, identifies questions, generates answers using a local LLM, and displays them in the terminal.

The application must:
- Capture system output audio without capturing the user's microphone.
- Process speech continuously with low latency.
- Generate concise, relevant interview answers.
- Maintain conversation context for follow-up questions.
- Operate entirely offline after installation and model downloads.
- Run without a graphical interface.

## 2. Technology Stack

| Component | Technology | Responsibility |
|---|---|---|
| Main application | Python 3.12+ | Application logic and orchestration |
| Audio capture | PipeWire (`parec` / PulseAudio compatibility) | Capture system output |
| Audio processing | NumPy | Audio buffers and format conversion |
| Voice activity detection | Silero VAD | Detect speech segments |
| Speech recognition | whisper.cpp | Local speech-to-text |
| LLM inference | llama.cpp | Local model inference |
| Language model | Qwen3 8B GGUF Q4_K_M | Interview answer generation |
| LLM communication | Local HTTP API | Python-to-llama-server communication |
| Concurrency | asyncio | Coordinate pipeline components |
| Testing | pytest | Automated testing |
| Hardware acceleration | NVIDIA CUDA | GPU-accelerated LLM inference |

Do not introduce additional frameworks or technologies without a clear technical justification.

## 3. Hardware Constraints

Target development hardware:

- CPU: AMD Ryzen 7 5800H (8 cores / 16 threads).
- GPU: NVIDIA RTX 3070 Laptop (8 GB VRAM).
- RAM: 14 GB available to Linux.

Resource allocation:
- Qwen3 runs on the GPU using CUDA.
- Whisper initially runs on the CPU.
- Silero VAD and application orchestration run on the CPU.
- Keep Qwen loaded throughout application execution.
- Account for desktop GPU memory consumption.
- Do not assume both models can fit in VRAM simultaneously.
- Optimize only after measuring actual performance.

## 4. Application Architecture

Use a modular, asynchronous, single-application architecture.

The Python application coordinates independent processing components. llama.cpp runs as a separate local inference process. whisper.cpp is invoked locally by the transcription component.

Do not introduce microservices, message brokers, databases, containers, or distributed infrastructure.

### Components

**AudioCapture**
- Reads audio from a configured PipeWire monitor source.
- Outputs continuous PCM audio chunks.
- Does not capture microphone input.

**VAD**
- Receives audio chunks.
- Uses Silero VAD to detect speech.
- Produces completed speech segments.

**Transcriber**
- Receives speech segments.
- Uses whisper.cpp to produce text and timestamps.
- Preserves chronological ordering.

**ConversationManager**
- Receives transcription results.
- Maintains conversation history.
- Identifies complete interviewer questions.
- Detects follow-up questions.
- Prevents duplicate question processing.

**AnswerGenerator**
- Receives structured questions and relevant context.
- Constructs prompts using the candidate profile and conversation history.
- Sends requests to llama.cpp.
- Returns generated answers.

**TerminalOutput**
- Displays recognized questions and generated answers.
- Provides concise operational status and error messages.

**Application**
- Owns component lifecycle.
- Coordinates asynchronous processing.
- Manages queues, cancellation, errors, and graceful shutdown.

### Data Flow

```text
              SYSTEM AUDIO
                    |
                    v
              AudioCapture
                    |
                    v
                Audio Queue
                    |
                    v
                   VAD
                    |
                    v
              Speech Segments
                    |
                    v
               Transcriber
                    |
                    v
              Transcript Queue
                    |
                    v
           ConversationManager
                    |
                    v
             Question Events
                    |
                    v
             AnswerGenerator
                    |
                    v
               llama.cpp
                    |
                    v
              Generated Answer
                    |
                    v
              TerminalOutput
```

ConversationManager also maintains the context required by AnswerGenerator.

### Communication

- Use `asyncio` for application-level coordination.
- Use bounded `asyncio.Queue` instances between pipeline stages.
- Define typed data structures for audio chunks, speech segments, transcripts, questions, and generated answers.
- Keep component interfaces explicit.
- Do not share mutable state between components unnecessarily.
- Audio capture must never wait for transcription or LLM inference.
- Slow inference must not block incoming audio.
- Preserve event ordering and handle backpressure explicitly.

## 5. LLM Configuration

Use Qwen3 8B GGUF Q4_K_M through llama.cpp.

- Run llama-server as a separate local process.
- Bind the inference server to `127.0.0.1`.
- Use CUDA GPU offloading.
- Start with a 4096-token context.
- Keep model and inference settings configurable.
- Use a persistent model instance.
- Maintain a limited conversation history.
- Generate concise answers suitable for spoken delivery.

The candidate profile should be stored separately from application logic and injected into prompts through configuration.

The model must never invent the candidate's professional experience or qualifications.

## 6. Speech Recognition Configuration

Use whisper.cpp with the `base.en` model initially.

- Run inference on CPU.
- Use 16 kHz mono PCM audio.
- Process completed VAD segments.
- Preserve timestamps where available.
- Benchmark `small.en` before changing the default model.

Keep transcription implementation isolated so model configuration can change without modifying the rest of the application.

## 7. Project Structure

Use the following initial structure. Adjust only when implementation demonstrates a concrete need.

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

Do not create every file immediately. Introduce modules as their corresponding implementation steps are reached.

## 8. Architectural Rules

- Follow this architecture throughout the implementation.
- Do not independently redesign component boundaries.
- Do not introduce alternative technologies without justification.
- Keep model inference separate from application orchestration.
- Keep audio capture independent from downstream processing.
- Use typed interfaces between components.
- Keep configuration centralized.
- Avoid unnecessary abstractions and premature optimization.
- Preserve offline operation and microphone exclusion.
- Implement and test components incrementally according to the implementation plan.

# Implementation Plan

## Phase 1 — Project Setup

### 1. Initialize the project
- Create the Python project structure.
- Configure dependency management, pytest, linting, formatting, and type checking.
- Implement application entry point.
- Add configuration loading and structured logging.
- Add startup validation for required binaries and model files.

**Result:** A runnable Python application with validated configuration and clean shutdown.

### 2. Integrate llama.cpp and Qwen3
- Build llama.cpp with CUDA support.
- Download Qwen3 8B Q4_K_M GGUF.
- Configure llama-server for the RTX 3070.
- Implement a Python client for the local inference API.
- Add prompt submission, response parsing, timeouts, and error handling.
- Benchmark inference latency and VRAM usage.

**Result:** The application can submit prompts to Qwen3 and receive answers locally.

### 3. Implement basic answer generation
- Define the interview copilot system prompt.
- Add candidate profile configuration.
- Implement prompt construction.
- Set answer length and generation parameters.
- Ensure the model does not invent candidate experience.
- Add tests for technical and behavioral questions.

**Result:** The application can generate relevant interview answers using candidate context.

## Phase 2 — Audio Processing

### 4. Implement system audio capture
- Identify PipeWire monitor sources.
- Implement continuous audio capture.
- Exclude microphone input.
- Convert audio to mono, 16 kHz PCM.
- Implement chunk buffering and device error handling.

**Result:** The application continuously captures interviewer audio.

### 5. Integrate Silero VAD
- Integrate Silero VAD.
- Process incoming audio chunks.
- Detect speech start and end.
- Handle pauses and configurable silence thresholds.
- Preserve audio across chunk boundaries.

**Result:** The application extracts speech segments from continuous audio.

### 6. Integrate whisper.cpp
- Build whisper.cpp with the appropriate CPU configuration.
- Download the `base.en` model.
- Implement a Python transcription interface.
- Transcribe VAD-generated speech segments.
- Preserve timestamps and chronological ordering.
- Prevent duplicate transcription.
- Benchmark `base.en` against `small.en`.

**Result:** The application converts captured interviewer speech into text.

### 7. Connect audio capture and transcription
- Connect audio capture, VAD, and Whisper.
- Implement asynchronous processing.
- Use bounded queues between components.
- Ensure transcription does not block audio capture.
- Handle processing delays and failures.
- Add a temporary terminal output for recognized speech.

**Result:** The application continuously displays interviewer speech as text.

## Phase 3 — Interview Intelligence

### 8. Implement conversation management
- Maintain chronological conversation history.
- Distinguish questions from statements and filler.
- Identify complete questions.
- Handle multi-sentence questions and follow-ups.
- Prevent duplicate question detection.
- Limit retained conversation context.

**Result:** The application identifies interviewer questions from transcripts.

### 9. Connect question detection to Qwen3
- Pass detected questions to the answer generation component.
- Include relevant conversation history and candidate context.
- Handle incomplete questions and follow-up context.
- Prevent duplicate inference requests.
- Handle inference timeouts and cancellation.

**Result:** The application automatically generates answers to interviewer questions.

### 10. Implement terminal interface
- Display recognized questions.
- Display generated answers.
- Distinguish transcription from generated responses.
- Keep output concise and readable.
- Display component errors and status.
- Avoid excessive partial transcription output.

**Result:** A usable terminal-based interview copilot.

## Phase 4 — Integration and Optimization

### 11. Implement complete pipeline lifecycle
- Implement coordinated startup and shutdown.
- Handle background tasks and subprocess lifecycle.
- Ensure audio capture continues during LLM inference.
- Handle bounded queues and backpressure.
- Implement recovery from component failures.
- Verify graceful shutdown.

**Result:** A continuously running application with reliable component coordination.

### 12. Test and optimize
- Add end-to-end tests using recorded audio.
- Test silence, background noise, pauses, and interrupted speech.
- Test multi-sentence and follow-up questions.
- Measure latency across every pipeline stage.
- Measure CPU, RAM, and VRAM consumption.
- Optimize VAD thresholds, audio chunk sizes, and model configuration.
- Benchmark alternative Whisper models.
- Verify long-running stability.

**Result:** A stable, optimized application running locally on the target hardware.

---

## Implementation Rules

- Each step must leave the project in a working, testable state.
- Do not implement functionality belonging to later steps.
- Run applicable tests and runtime verification before proceeding.
- Update this plan only when implementation findings justify a change.
