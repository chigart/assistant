import pytest

from interview_copilot.audio.transcriber import TranscriptSegment
from interview_copilot.conversation import (
    MAX_ENTRY_CHARACTERS,
    MAX_HISTORY_CHARACTERS,
    MAX_HISTORY_ENTRIES,
    ConversationManager,
    ConversationSentence,
)


def _transcript(start: float, end: float, text: str) -> TranscriptSegment:
    return TranscriptSegment(start, end, text)


def test_splits_russian_sentences_on_shared_terminal_punctuation() -> None:
    conversation = ConversationManager()

    sentences = conversation.process(
        _transcript(0.0, 3.0, "Здравствуйте. Как проходит интервью? Я готов!")
    )

    assert [sentence.text for sentence in sentences] == [
        "Здравствуйте.",
        "Как проходит интервью?",
        "Я готов!",
    ]
    assert all(not hasattr(sentence, "kind") for sentence in sentences)


def test_splits_english_sentences_without_splitting_title_or_decimal() -> None:
    conversation = ConversationManager()

    sentences = conversation.process(
        _transcript(0.0, 3.0, "Dr. Smith measured 3.14 units, e.g. 3.14. Then he left.")
    )

    assert [sentence.text for sentence in sentences] == [
        "Dr. Smith measured 3.14 units, e.g. 3.14.",
        "Then he left.",
    ]


def test_splits_full_transcript_before_limiting_individual_sentences() -> None:
    conversation = ConversationManager()
    text = " ".join(f"Sentence {index}." for index in range(300))

    sentences = conversation.process(_transcript(0.0, 3.0, text))

    assert len(sentences) == 300
    assert sentences[0].text == "Sentence 0."
    assert sentences[-1].text == "Sentence 299."
    assert len(conversation.history) == MAX_HISTORY_ENTRIES
    assert conversation.history[-1].text == "Sentence 299."


@pytest.mark.parametrize("abbreviation", ("e.g.", "i.e."))
def test_keeps_latin_abbreviation_attached_before_uppercase_word(abbreviation: str) -> None:
    conversation = ConversationManager()

    sentences = conversation.process(
        _transcript(0.0, 2.0, f"Use {abbreviation} Python for this task.")
    )

    assert [sentence.text for sentence in sentences] == [
        f"Use {abbreviation} Python for this task."
    ]


def test_handles_common_russian_abbreviations_and_sentence_ends() -> None:
    conversation = ConversationManager()

    sentences = conversation.process(
        _transcript(
            0.0,
            4.0,
            "Съездили в г. Москве. В списке яблоки и т. д. Затем уехали.",
        )
    )

    assert [sentence.text for sentence in sentences] == [
        "Съездили в г. Москве.",
        "В списке яблоки и т. д.",
        "Затем уехали.",
    ]


def test_joins_transcript_fragments_before_emitting_sentences() -> None:
    conversation = ConversationManager()

    assert conversation.process(_transcript(0.0, 1.0, "Часть первая")) == ()
    sentences = conversation.process(_transcript(1.1, 2.0, " закончилась. Часть вторая!"))

    assert [sentence.text for sentence in sentences] == [
        "Часть первая закончилась.",
        "Часть вторая!",
    ]
    assert [(sentence.start_seconds, sentence.end_seconds) for sentence in sentences] == [
        (0.0, 2.0),
        (1.1, 2.0),
    ]


def test_flushes_unterminated_fragment_after_a_gap_or_capture_end() -> None:
    conversation = ConversationManager()
    conversation.process(_transcript(0.0, 1.0, "Первая часть"))

    after_gap = conversation.process(_transcript(5.0, 6.0, "Вторая часть."))

    assert [sentence.text for sentence in after_gap] == ["Первая часть", "Вторая часть."]
    assert conversation.finish() == ()

    conversation.process(_transcript(7.0, 8.0, "Последний фрагмент"))
    assert [sentence.text for sentence in conversation.finish()] == ["Последний фрагмент"]


def test_repeated_sentences_are_preserved() -> None:
    conversation = ConversationManager()

    first = conversation.process(_transcript(0.0, 1.0, "Всё готово."))
    repeated = conversation.process(_transcript(2.0, 3.0, "Всё готово."))

    assert [sentence.text for sentence in first + repeated] == ["Всё готово.", "Всё готово."]
    assert [sentence.text for sentence in conversation.history] == [
        "Всё готово.",
        "Всё готово.",
    ]


def test_sentence_callback_receives_only_chronologically_prior_history() -> None:
    events: list[tuple[str, tuple[str, ...]]] = []

    def on_sentence(
        sentence: ConversationSentence, history: tuple[ConversationSentence, ...]
    ) -> None:
        events.append((sentence.text, tuple(item.text for item in history)))

    conversation = ConversationManager(on_sentence=on_sentence)
    conversation.process(_transcript(10.0, 11.0, "Later."))
    conversation.process(_transcript(0.0, 1.0, "Earlier."))
    conversation.process(_transcript(12.0, 13.0, "Final fragment"))
    conversation.finish()

    assert events == [
        ("Later.", ()),
        ("Earlier.", ()),
        ("Final fragment", ("Earlier.", "Later.")),
    ]


def test_multi_part_question_and_follow_up_keep_prior_context() -> None:
    events: list[tuple[str, tuple[str, ...]]] = []

    def on_sentence(
        sentence: ConversationSentence,
        history: tuple[ConversationSentence, ...],
    ) -> None:
        events.append((sentence.text, tuple(item.text for item in history)))

    conversation = ConversationManager(on_sentence=on_sentence)
    conversation.process(_transcript(0.0, 2.0, "How would you design a durable queue?"))
    conversation.process(_transcript(2.1, 4.0, "How would you recover after an interruption?"))

    assert events == [
        ("How would you design a durable queue?", ()),
        (
            "How would you recover after an interruption?",
            ("How would you design a durable queue?",),
        ),
    ]


def test_history_is_bounded_by_item_and_character_limits() -> None:
    conversation = ConversationManager()
    text = "Предложение " + "я" * MAX_ENTRY_CHARACTERS + "."

    for index in range(110):
        conversation.process(_transcript(float(index), float(index + 1), text))

    assert len(conversation.history) <= MAX_HISTORY_ENTRIES
    assert sum(len(sentence.text) for sentence in conversation.history) <= MAX_HISTORY_CHARACTERS
    assert all(len(sentence.text) <= MAX_ENTRY_CHARACTERS for sentence in conversation.history)


@pytest.mark.parametrize(
    "transcript",
    (
        TranscriptSegment(-1.0, 0.0, "Ошибка."),
        TranscriptSegment(1.0, 0.0, "Ошибка."),
        TranscriptSegment(float("nan"), 1.0, "Ошибка."),
        TranscriptSegment(0.0, 1.0, "  "),
    ),
)
def test_invalid_transcript_is_rejected(transcript: TranscriptSegment) -> None:
    with pytest.raises(ValueError, match="Transcript timestamps"):
        ConversationManager().process(transcript)
