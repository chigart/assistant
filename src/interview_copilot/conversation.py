"""Bounded in-memory history with language-neutral sentence segmentation."""

import math
import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass

from interview_copilot.audio.transcriber import TranscriptSegment

MAX_HISTORY_ENTRIES = 100
MAX_HISTORY_CHARACTERS = 12_000
MAX_ENTRY_CHARACTERS = 2_000
MAX_PENDING_SEGMENTS = 12
MAX_PENDING_DURATION_SECONDS = 45.0
SENTENCE_CONTINUATION_GAP_SECONDS = 3.0

_SENTENCE_END = re.compile(r"([.!?…。！？]+)([\"'»”’)\]}]*)(?=\s|$)")
_LATIN_ABBREVIATIONS = frozenset(
    {"e.g", "i.e", "mr", "mrs", "ms", "dr", "prof", "vs", "etc", "inc", "no"}
)
_RUSSIAN_ABBREVIATIONS = frozenset(
    {"г", "ул", "д", "им", "обл", "стр", "рис", "см", "кв", "руб", "тыс", "млн", "акад", "доц"}
)
_RUSSIAN_MULTI_ABBREVIATION = re.compile(r"(?:и\s+)?т\.\s*[декп]$", re.IGNORECASE)


@dataclass(frozen=True)
class ConversationSentence:
    """A sentence and the source transcript interval containing it."""

    start_seconds: float
    end_seconds: float
    text: str


class ConversationManager:
    """Split transcript text into sentences and retain bounded history."""

    def __init__(
        self,
        on_sentence: Callable[[ConversationSentence, tuple[ConversationSentence, ...]], None]
        | None = None,
    ) -> None:
        self._on_sentence = on_sentence
        self._history: list[ConversationSentence] = []
        self._history_characters = 0
        self._pending_text = ""
        self._pending_start_seconds: float | None = None
        self._pending_end_seconds: float | None = None
        self._pending_segments = 0

    @property
    def history(self) -> tuple[ConversationSentence, ...]:
        """Return retained sentences in chronological order."""

        return tuple(self._history)

    def process(self, transcript: TranscriptSegment) -> tuple[ConversationSentence, ...]:
        """Consume transcript text and return sentences completed by it."""

        _validate_transcript(transcript)
        detected: list[ConversationSentence] = []
        if (
            self._pending_text
            and self._pending_end_seconds is not None
            and transcript.start_seconds - self._pending_end_seconds
            > SENTENCE_CONTINUATION_GAP_SECONDS
        ):
            detected.extend(self._finish_pending())

        text = transcript.text.strip()
        pending_before = self._pending_text
        separator = " " if pending_before and text else ""
        combined = f"{pending_before}{separator}{text}"
        current_start = len(pending_before) + len(separator)
        start_seconds = (
            transcript.start_seconds
            if self._pending_start_seconds is None
            else self._pending_start_seconds
        )
        sentences, remainder, remainder_start = _split_complete_sentences(combined)
        for sentence, sentence_start, sentence_end in sentences:
            item = ConversationSentence(
                start_seconds=(
                    self._pending_start_seconds
                    if self._pending_start_seconds is not None and sentence_start < current_start
                    else transcript.start_seconds
                ),
                end_seconds=(
                    self._pending_end_seconds
                    if self._pending_end_seconds is not None and sentence_end <= current_start
                    else transcript.end_seconds
                ),
                text=_limit_text(sentence),
            )
            detected.append(item)
            self._retain(item)

        if remainder:
            self._pending_text = remainder
            self._pending_start_seconds = (
                start_seconds if remainder_start < current_start else transcript.start_seconds
            )
            self._pending_end_seconds = transcript.end_seconds
            self._pending_segments = (
                self._pending_segments + 1 if remainder_start < current_start else 1
            )
            if (
                len(remainder) >= MAX_ENTRY_CHARACTERS
                or self._pending_segments >= MAX_PENDING_SEGMENTS
                or transcript.end_seconds - self._pending_start_seconds
                >= MAX_PENDING_DURATION_SECONDS
            ):
                detected.extend(self._finish_pending())
        else:
            self._clear_pending()
        return tuple(detected)

    def finish(self) -> tuple[ConversationSentence, ...]:
        """Retain a final unterminated fragment when capture ends."""

        return self._finish_pending()

    def _finish_pending(self) -> tuple[ConversationSentence, ...]:
        if not self._pending_text:
            return ()
        if self._pending_start_seconds is None or self._pending_end_seconds is None:
            raise RuntimeError("Pending sentence is missing its source timestamps")
        item = ConversationSentence(
            self._pending_start_seconds,
            self._pending_end_seconds,
            _limit_text(self._pending_text),
        )
        self._clear_pending()
        self._retain(item)
        return (item,)

    def _clear_pending(self) -> None:
        self._pending_text = ""
        self._pending_start_seconds = None
        self._pending_end_seconds = None
        self._pending_segments = 0

    def _retain(self, item: ConversationSentence) -> None:
        index = bisect_right(
            [(entry.start_seconds, entry.end_seconds) for entry in self._history],
            (item.start_seconds, item.end_seconds),
        )
        self._history.insert(index, item)
        self._history_characters += len(item.text)
        while (
            len(self._history) > MAX_HISTORY_ENTRIES
            or self._history_characters > MAX_HISTORY_CHARACTERS
        ):
            removed = self._history.pop(0)
            self._history_characters -= len(removed.text)
            index -= 1
        if self._on_sentence is not None:
            self._on_sentence(item, tuple(self._history[: max(index, 0)]))


def _validate_transcript(transcript: TranscriptSegment) -> None:
    if (
        not math.isfinite(transcript.start_seconds)
        or not math.isfinite(transcript.end_seconds)
        or transcript.start_seconds < 0
        or transcript.end_seconds < transcript.start_seconds
        or not transcript.text.strip()
    ):
        raise ValueError(
            "Transcript timestamps must be non-negative and ordered, with nonempty text"
        )


def _split_complete_sentences(
    text: str,
) -> tuple[list[tuple[str, int, int]], str, int]:
    sentences: list[tuple[str, int, int]] = []
    cursor = 0
    for match in _SENTENCE_END.finditer(text):
        if _is_abbreviation_period(text, match):
            continue
        sentence = text[cursor : match.end()].strip()
        if sentence:
            leading_space = len(text[cursor : match.end()]) - len(
                text[cursor : match.end()].lstrip()
            )
            sentences.append((sentence, cursor + leading_space, match.end()))
        cursor = match.end()

    remainder = text[cursor:].strip()
    remainder_start = cursor + len(text[cursor:]) - len(text[cursor:].lstrip())
    return sentences, remainder, remainder_start


def _is_abbreviation_period(text: str, match: re.Match[str]) -> bool:
    punctuation = match.group(1)
    if punctuation != ".":
        return False
    period_index = match.start(1)
    if (
        period_index > 0
        and match.end() < len(text)
        and text[period_index - 1].isdigit()
        and text[match.end()].isdigit()
    ):
        return True

    prefix = unicodedata.normalize("NFKC", text[:period_index]).casefold().rstrip()
    token_match = re.search(r"([\w]+)$", prefix)
    if token_match is None:
        return False
    token = token_match.group(1)
    following = text[match.end() :]
    next_match = re.search(r"[\w]+", following)
    if next_match is None:
        return False
    next_word = next_match.group()

    if _RUSSIAN_MULTI_ABBREVIATION.search(prefix):
        return not next_word[0].isupper()
    if token == "т" and re.match(r"\s*[декп]\.", following, re.IGNORECASE):
        return True
    if re.search(r"\b(?:e\.g|i\.e)$", prefix):
        return True
    if len(token) == 1 and token.isalpha() and next_word[0].isupper():
        return True
    if token in {"mr", "mrs", "ms", "dr", "prof"}:
        return True
    if token in _RUSSIAN_ABBREVIATIONS and next_word[0].isupper():
        return True
    if token in _LATIN_ABBREVIATIONS or token in _RUSSIAN_ABBREVIATIONS:
        return not next_word[0].isupper()
    return False


def _limit_text(text: str) -> str:
    if len(text) <= MAX_ENTRY_CHARACTERS:
        return text
    return f"{text[: MAX_ENTRY_CHARACTERS - 3]}..."
