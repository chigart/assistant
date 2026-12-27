"""Loading candidate facts from a local profile file."""

from pathlib import Path


class CandidateProfileError(ValueError):
    """The configured candidate profile could not be used."""


def load_candidate_profile(path: str | None) -> str | None:
    """Read and validate an optional UTF-8 candidate profile."""

    if path is None:
        return None

    try:
        profile = Path(path).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise CandidateProfileError(f"Could not read candidate profile file: {path}") from error

    if not profile:
        raise CandidateProfileError(f"Candidate profile file is empty: {path}")

    return profile
