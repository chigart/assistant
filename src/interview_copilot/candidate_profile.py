"""Loading candidate facts from a local profile file."""

from pathlib import Path

MAX_PROFILE_BYTES = 16_384
PROMPT_CONTEXT_RESERVE_TOKENS = 512


class CandidateProfileError(ValueError):
    """The configured candidate profile could not be used."""


def candidate_profile_max_bytes(context_tokens: int, response_tokens: int) -> int:
    """Return a conservative byte budget for profile facts within the model context."""

    return min(
        MAX_PROFILE_BYTES,
        context_tokens - response_tokens - PROMPT_CONTEXT_RESERVE_TOKENS,
    )


def load_candidate_profile(
    path: str | None,
    *,
    max_bytes: int = MAX_PROFILE_BYTES,
) -> str | None:
    """Read and validate an optional UTF-8 candidate profile."""

    if path is None:
        return None

    if max_bytes <= 0:
        raise CandidateProfileError(
            "Configured Ollama context leaves no budget for a candidate profile; "
            "increase OLLAMA_NUM_CTX or reduce OLLAMA_NUM_PREDICT"
        )

    try:
        with Path(path).open("rb") as profile_file:
            content = profile_file.read(max_bytes + 1)
    except (OSError, UnicodeError) as error:
        raise CandidateProfileError(f"Could not read candidate profile file: {path}") from error

    if len(content) > max_bytes:
        raise CandidateProfileError(
            f"Candidate profile exceeds the configured limit of {max_bytes} bytes: {path}"
        )

    try:
        profile = content.decode("utf-8").strip()
    except UnicodeError as error:
        raise CandidateProfileError(
            f"Could not read candidate profile file as UTF-8: {path}"
        ) from error

    if not profile:
        raise CandidateProfileError(f"Candidate profile file is empty: {path}")

    return profile
