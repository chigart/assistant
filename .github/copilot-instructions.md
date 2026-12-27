# Project Instructions

## Engineering Principles

- Follow existing architecture and conventions.
- Prefer simple, modular, maintainable solutions.
- Keep components loosely coupled.
- Avoid unnecessary abstractions, duplicated logic, and overengineering.
- Handle errors explicitly. Never silently ignore exceptions.
- Use configuration instead of hardcoded environment-specific values.
- Keep audio capture independent of transcription and inference.
- Avoid blocking operations in asynchronous execution paths.
- Use bounded queues and buffers. Prevent audio loss and unbounded memory growth.
- Measure performance before introducing optimizations.

## Code Quality

- Use Python type hints and descriptive names.
- Keep functions and classes focused.
- Prefer small, readable functions.
- Use structured logging instead of print statements.
- Do not write code comments, except Python docstrings.
- Fix all Pylance errors.
- Keep individual files below 600 lines; refactor larger files.

## Testing

- Write meaningful tests that try to expose bugs and edge cases.
- Add or update applicable unit, integration, regression, and performance tests.
- Test audio boundaries, silence, pauses, duplicate segments, and device failures.
- Test inference errors, timeouts, context limits, and cancellation.
- Verify that slow inference does not block audio capture.
- Use mocks for unit tests and real local models for selected integration tests.
- Never weaken tests or assertions just to make them pass.

## Security and Configuration

- Never hardcode secrets or commit `.env` files.
- Provide `.env.example` when adding environment variables.
- Validate configuration and fail early on missing dependencies or models.
- Restrict inference services to localhost.
- Do not log sensitive conversation content unnecessarily.
- Do not retain audio or transcripts unnecessarily.

## Documentation

- Only update `README.md` with brief setup and execution instructions.
- Keep `docs/INDEX.md` limited to a short project structure overview.
- Do not create other documentation files.
- Do not document planned functionality as implemented.

## GitHub Copilot Agent Guidelines

### Before Making Changes

1. Inspect relevant files and existing implementation.
2. Read applicable documentation and tests.
3. Understand existing conventions and dependencies.
4. Identify potential side effects and resource implications.

### When Making Changes

- Implement only the requested task.
- Avoid unrelated modifications and unrequested features.
- Do not silently change architectural decisions.
- Do not add dependencies without justification.
- Prefer small, incremental changes.
- Reuse existing functionality where appropriate.

### After Making Changes

1. Review modified files.
2. Run applicable tests, linting, and type checking.
3. Perform runtime verification for affected components.
4. Investigate and fix introduced failures.
5. Report actual results and remaining issues.

### Runtime Verification

- Verify actual functionality, not just successful process startup.
- Test audio capture, transcription, and inference when affected.
- Check CPU, RAM, and VRAM consumption when relevant.
- Verify graceful shutdown and subprocess cleanup.
- Never claim unverified functionality works.
- Never suppress failures or modify production behavior just to pass tests.

## Verification Report

At the end of each task, briefly report:

- **Changed:** What was implemented.
- **Passed:** Checks that passed.
- **Failed:** Checks that failed.
- **Not executed:** Relevant checks not run.
- **Remaining issues:** Known limitations or manual verification required.

Never commit to git.