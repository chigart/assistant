"""Reference transcript cleanup and accuracy metrics for local benchmarks."""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_CHAPTER_HEADING = re.compile(r"^\s*chapter\s+\d+\s*:", re.IGNORECASE)
_TIMESTAMP_PREFIX = re.compile(
    r"^\s*\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?\s*"
    r"(?:(?:\d+\s+minutes?,\s*)?\d+\s+seconds?\s*)?",
    re.IGNORECASE,
)
_TRANSCRIPT_WORD = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class TranscriptAccuracy:
    """Word and character error rates normalized to the reference transcript."""

    word_error_rate: float
    character_error_rate: float


def load_reference_transcript(path: str | Path) -> str:
    """Read plain text or timestamped chaptered transcript text for scoring."""

    text = Path(path).read_text(encoding="utf-8-sig")
    lines: list[str] = []
    for line in text.splitlines():
        if _CHAPTER_HEADING.match(line):
            continue
        line = _TIMESTAMP_PREFIX.sub("", line, count=1)
        if line.strip():
            lines.append(line.strip())
    reference = "\n".join(lines)
    if not _normalized_words(reference):
        raise ValueError(f"Reference transcript '{path}' contains no spoken words")
    return reference


def validate_reference_transcript(reference: str) -> None:
    """Reject reference inputs that contain no words to score against."""

    if not _normalized_words(reference):
        raise ValueError("Reference transcript must contain at least one word")


def score_transcript(reference: str, hypothesis: str) -> TranscriptAccuracy:
    """Return punctuation-insensitive WER and CER with whitespace normalized."""

    reference_words = _normalized_words(reference)
    if not reference_words:
        raise ValueError("Reference transcript must contain at least one word")
    hypothesis_words = _normalized_words(hypothesis)
    reference_characters = tuple(" ".join(reference_words))
    hypothesis_characters = tuple(" ".join(hypothesis_words))
    return TranscriptAccuracy(
        word_error_rate=_edit_distance(reference_words, hypothesis_words) / len(reference_words),
        character_error_rate=(
            _edit_distance(reference_characters, hypothesis_characters) / len(reference_characters)
        ),
    )


def _normalized_words(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return tuple(_TRANSCRIPT_WORD.findall(normalized))


def _edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference

    previous_row = list(range(len(hypothesis) + 1))
    for reference_index, reference_item in enumerate(reference, start=1):
        current_row = [reference_index]
        for hypothesis_index, hypothesis_item in enumerate(hypothesis, start=1):
            current_row.append(
                min(
                    current_row[-1] + 1,
                    previous_row[hypothesis_index] + 1,
                    previous_row[hypothesis_index - 1] + (reference_item != hypothesis_item),
                )
            )
        previous_row = current_row
    return previous_row[-1]
