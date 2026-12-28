import pytest

from interview_copilot.benchmark_accuracy import (
    TranscriptAccuracy,
    load_reference_transcript,
    score_transcript,
)


def test_load_reference_transcript_removes_timestamps_and_chapter_headings(
    tmp_path,
) -> None:
    transcript_path = tmp_path / "reference.md"
    transcript_path.write_text(
        "0:1010 secondsКто вы?\n"
        "Chapter 3: Как и кому помогает транскрибатор?\n"
        "2:022 minutes, 2 secondsЭто тест.\n",
        encoding="utf-8",
    )

    assert load_reference_transcript(transcript_path) == "Кто вы?\nЭто тест."


def test_score_transcript_normalizes_case_punctuation_and_word_hyphens() -> None:
    assert score_transcript("Привет, мир! Follow up.", "ПРИВЕТ МИР follow-up") == (
        TranscriptAccuracy(0.0, 0.0)
    )


def test_score_transcript_counts_insertions_substitutions_and_deletions() -> None:
    assert score_transcript("one two three", "one too") == TranscriptAccuracy(
        word_error_rate=2 / 3,
        character_error_rate=7 / 13,
    )


def test_score_transcript_requires_nonempty_reference() -> None:
    with pytest.raises(ValueError, match="at least one word"):
        score_transcript(" , . ", "recognized words")
