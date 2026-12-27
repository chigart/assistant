import pytest

from interview_copilot.candidate_profile import (
    CandidateProfileError,
    candidate_profile_max_bytes,
    load_candidate_profile,
)


def test_load_candidate_profile_returns_none_when_unset() -> None:
    assert load_candidate_profile(None) is None


def test_load_candidate_profile_reads_and_strips_utf8_text(tmp_path) -> None:
    profile_path = tmp_path / "profile.txt"
    profile_path.write_text("  Python experience\n", encoding="utf-8")

    assert load_candidate_profile(str(profile_path)) == "Python experience"


def test_load_candidate_profile_reports_missing_file(tmp_path) -> None:
    with pytest.raises(CandidateProfileError, match="Could not read candidate profile file"):
        load_candidate_profile(str(tmp_path / "missing.txt"))


def test_load_candidate_profile_rejects_empty_file(tmp_path) -> None:
    profile_path = tmp_path / "profile.txt"
    profile_path.write_text("  \n", encoding="utf-8")

    with pytest.raises(CandidateProfileError, match="is empty"):
        load_candidate_profile(str(profile_path))


def test_load_candidate_profile_reports_invalid_utf8(tmp_path) -> None:
    profile_path = tmp_path / "profile.txt"
    profile_path.write_bytes(b"\xff")

    with pytest.raises(CandidateProfileError, match="Could not read candidate profile file"):
        load_candidate_profile(str(profile_path))


def test_load_candidate_profile_enforces_prompt_budget(tmp_path) -> None:
    profile_path = tmp_path / "profile.txt"
    profile_path.write_text("12345", encoding="utf-8")

    with pytest.raises(CandidateProfileError, match="configured limit of 4 bytes"):
        load_candidate_profile(str(profile_path), max_bytes=4)


def test_candidate_profile_budget_reserves_response_and_prompt_tokens() -> None:
    assert candidate_profile_max_bytes(4096, 512) == 3072
    assert candidate_profile_max_bytes(1024, 512) == 0
