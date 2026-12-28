"""Terminal presentation for capture-mode question-answer pairs."""

import sys
from typing import TextIO

from interview_copilot.audio.transcriber import TranscriptSegment
from interview_copilot.conversation import ConversationSentence


class TranscriptionOutput:
    """Print recognized speech in transcription-only mode."""

    def __init__(self, stdout: TextIO | None = None) -> None:
        self._stdout = stdout if stdout is not None else sys.stdout

    def transcript(self, segment: TranscriptSegment) -> None:
        """Print one recognized transcript entry."""

        self._stdout.write(f"{segment.text}\n")
        self._stdout.flush()


class TerminalOutput:
    """Render streamed question-answer pairs without blocking on inference."""

    def __init__(
        self,
        stdout: TextIO | None = None,
    ) -> None:
        self._stdout = stdout if stdout is not None else sys.stdout
        self._answer_line_open = False

    def answer_chunk(self, sentence: ConversationSentence, chunk: str) -> None:
        """Write an answer chunk after its question, opening the pair as needed."""

        if not self._answer_line_open:
            self._stdout.write(f"Question: {sentence.text}\nAnswer: ")
            self._answer_line_open = True
        self._stdout.write(chunk)
        self._stdout.flush()

    def answer_finished(self) -> None:
        """Close a completed question-answer pair."""

        self.finish_answer()

    def finish_answer(self) -> None:
        """Close a streamed answer line before writing other terminal content."""

        if self._answer_line_open:
            self._stdout.write("\n")
            self._stdout.flush()
            self._answer_line_open = False
