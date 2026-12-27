import pytest

from interview_copilot.llm.prompts import OUT_OF_SCOPE_NOTICE, SYSTEM_PROMPT, build_messages


def test_build_messages_includes_question_and_candidate_facts() -> None:
    messages = build_messages(
        "How would you optimize a database query?",
        "Built services with PostgreSQL.",
    )

    assert [message.role for message in messages] == ["system", "user"]
    assert messages[0].content == SYSTEM_PROMPT
    assert "Built services with PostgreSQL." in messages[1].content
    assert "How would you optimize a database query?" in messages[1].content


def test_build_messages_without_profile_avoids_candidate_claims() -> None:
    messages = build_messages("Explain a hash table.")

    assert "No candidate profile provided." in messages[1].content
    assert "do not make candidate-specific claims" in messages[0].content
    assert OUT_OF_SCOPE_NOTICE in messages[0].content


def test_build_messages_rejects_blank_question() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        build_messages("  ")
