import pytest

from interview_copilot.llm.prompts import (
    MAX_CONVERSATION_CONTEXT_CHARACTERS,
    MAX_CONVERSATION_CONTEXT_ENTRIES,
    NO_ANSWER_TOKEN,
    OUT_OF_SCOPE_NOTICE,
    SYSTEM_PROMPT,
    build_messages,
)


def test_build_messages_includes_question_and_candidate_facts() -> None:
    messages = build_messages(
        "How would you optimize a database query?",
        "Built services with PostgreSQL.",
    )

    assert [message.role for message in messages] == ["system", "user"]
    assert messages[0].content == SYSTEM_PROMPT
    assert "Built services with PostgreSQL." in messages[1].content
    assert "Latest sentence to consider:\nHow would you optimize a database query?" in (
        messages[1].content
    )


def test_build_messages_without_profile_avoids_candidate_claims() -> None:
    messages = build_messages("Explain a hash table.")

    assert "No candidate profile provided." in messages[1].content
    assert "do not make candidate-specific claims" in messages[0].content
    assert OUT_OF_SCOPE_NOTICE in messages[0].content
    assert NO_ANSWER_TOKEN in messages[0].content


def test_system_prompt_answers_spoken_questions_beyond_interview_topics() -> None:
    assert "on any topic" in SYSTEM_PROMPT
    assert "incomplete or lack punctuation" in SYSTEM_PROMPT
    assert "ordinary statements" in SYSTEM_PROMPT


def test_build_messages_includes_recent_history_in_chronological_order() -> None:
    messages = build_messages(
        "And what about its complexity?",
        conversation_history=("Explain a hash table.", "It maps keys to values."),
    )

    content = messages[1].content
    assert content.index("Explain a hash table.") < content.index("It maps keys to values.")
    assert "Latest sentence to consider:\nAnd what about its complexity?" in content


def test_build_messages_bounds_conversation_history() -> None:
    history = tuple(f"Sentence {index}." for index in range(MAX_CONVERSATION_CONTEXT_ENTRIES + 1))
    messages = build_messages("Latest.", conversation_history=history)

    assert "Sentence 0." not in messages[1].content
    assert f"Sentence {MAX_CONVERSATION_CONTEXT_ENTRIES}." in messages[1].content
    large_history = ("Too old.", "x" * MAX_CONVERSATION_CONTEXT_CHARACTERS)
    bounded_messages = build_messages("Latest.", conversation_history=large_history)
    assert "Too old." not in bounded_messages[1].content


def test_build_messages_rejects_blank_question() -> None:
    with pytest.raises(ValueError, match="sentence must not be empty"):
        build_messages("  ")
