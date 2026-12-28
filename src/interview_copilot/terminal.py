"""Terminal presentation for capture-mode sentences and answers."""

import sys
from typing import TextIO

from interview_copilot.conversation import ConversationSentence


class TerminalOutput:
    """Render completed sentences and streamed answers without blocking on inference."""

    def __init__(
        self,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
    ) -> None:
        self._stdout = stdout if stdout is not None else sys.stdout
        self._stderr = stderr if stderr is not None else sys.stderr
        self._answer_line_open = False
        self._active_answer: ConversationSentence | None = None

    def status(self, message: str) -> None:
        """Display a status separately from answer and sentence output."""

        self.finish_answer()
        self._stderr.write(f"Status: {message}\n")
        self._stderr.flush()

    def sentence(self, sentence: ConversationSentence) -> None:
        """Display one completed sentence with its source timestamps."""

        self.finish_answer()
        self._stdout.write(
            f"Sentence [{sentence.start_seconds:.2f}s - {sentence.end_seconds:.2f}s]: "
            f"{sentence.text}\n"
        )
        self._stdout.flush()

    def answer_chunk(self, sentence: ConversationSentence, chunk: str) -> None:
        """Write one streamed answer chunk, opening its timestamped line as needed."""

        if not self._answer_line_open:
            is_continuation = self._active_answer == sentence
            self._active_answer = sentence
            label = "Answer (continued)" if is_continuation else "Answer"
            self._stdout.write(
                f"{label} [{sentence.start_seconds:.2f}s - {sentence.end_seconds:.2f}s]: "
            )
            self._answer_line_open = True
        self._stdout.write(chunk)
        self._stdout.flush()

    def answer_finished(self) -> None:
        """Close a completed answer and clear its identity for the next request."""

        self.finish_answer()
        self._active_answer = None

    def finish_answer(self) -> None:
        """Close a streamed answer line before writing other terminal content."""

        if self._answer_line_open:
            self._stdout.write("\n")
            self._stdout.flush()
            self._answer_line_open = False
