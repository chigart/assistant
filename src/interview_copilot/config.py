"""Application configuration and validation."""

import ipaddress
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

SUPPORTED_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
SUPPORTED_WHISPER_LANGUAGE_IDS = frozenset(
    {
        "en",
        "zh",
        "de",
        "es",
        "ru",
        "ko",
        "fr",
        "ja",
        "pt",
        "tr",
        "pl",
        "ca",
        "nl",
        "ar",
        "sv",
        "it",
        "id",
        "hi",
        "fi",
        "vi",
        "he",
        "uk",
        "el",
        "ms",
        "cs",
        "ro",
        "da",
        "hu",
        "ta",
        "no",
        "th",
        "ur",
        "hr",
        "bg",
        "lt",
        "la",
        "mi",
        "ml",
        "cy",
        "sk",
        "te",
        "fa",
        "lv",
        "bn",
        "sr",
        "az",
        "sl",
        "kn",
        "et",
        "mk",
        "br",
        "eu",
        "is",
        "hy",
        "ne",
        "mn",
        "bs",
        "kk",
        "sq",
        "sw",
        "gl",
        "mr",
        "pa",
        "si",
        "km",
        "sn",
        "yo",
        "so",
        "af",
        "oc",
        "ka",
        "be",
        "tg",
        "sd",
        "gu",
        "am",
        "yi",
        "lo",
        "uz",
        "fo",
        "ht",
        "ps",
        "tk",
        "nn",
        "mt",
        "sa",
        "lb",
        "my",
        "bo",
        "tl",
        "mg",
        "as",
        "tt",
        "haw",
        "ln",
        "ha",
        "ba",
        "jw",
        "su",
        "yue",
    }
)


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration."""

    log_level: str = "INFO"
    candidate_profile_path: str | None = None
    audio_source: str | None = None
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:8b"
    ollama_timeout_seconds: float = 120.0
    ollama_num_ctx: int = 4096
    ollama_num_predict: int = 512
    ollama_temperature: float = 0.3
    ollama_top_p: float = 0.9
    ollama_think: bool = False


@dataclass(frozen=True)
class VadConfig:
    """Validated settings for local Silero VAD inference."""

    model_path: str | None = None
    threshold: float = 0.5
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 300
    speech_pad_ms: int = 100
    max_segment_duration_ms: int = 30_000


@dataclass(frozen=True)
class TranscriberConfig:
    """Settings for local whisper.cpp inference."""

    executable: str = "whisper-cli"
    base_model_path: str | None = None
    small_model_path: str | None = None
    timeout_seconds: float = 120.0
    language: str = "en"
    use_gpu: bool = False


def load_config(environ: Mapping[str, str] | None = None) -> AppConfig:
    """Load configuration from environment variables."""

    environment = _resolve_environment(environ)
    config = AppConfig(
        log_level=environment.get("APP_LOG_LEVEL", "INFO").strip().upper(),
        candidate_profile_path=environment.get("CANDIDATE_PROFILE_PATH", "").strip() or None,
        audio_source=environment.get("AUDIO_SOURCE", "").strip() or None,
        ollama_base_url=environment.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        .strip()
        .rstrip("/"),
        ollama_model=environment.get("OLLAMA_MODEL", "qwen3:8b").strip(),
        ollama_timeout_seconds=_read_float(environment, "OLLAMA_TIMEOUT_SECONDS", 120.0),
        ollama_num_ctx=_read_int(environment, "OLLAMA_NUM_CTX", 4096),
        ollama_num_predict=_read_int(environment, "OLLAMA_NUM_PREDICT", 512),
        ollama_temperature=_read_float(environment, "OLLAMA_TEMPERATURE", 0.3),
        ollama_top_p=_read_float(environment, "OLLAMA_TOP_P", 0.9),
        ollama_think=_read_bool(environment, "OLLAMA_THINK", False),
    )
    validate_config(config)
    return config


def load_vad_config(environ: Mapping[str, str] | None = None) -> VadConfig:
    """Load and validate settings required for Silero VAD."""

    environment = _resolve_environment(environ)
    config = VadConfig(
        model_path=environment.get("SILERO_VAD_MODEL_PATH", "").strip() or None,
        threshold=_read_float(environment, "SILERO_VAD_THRESHOLD", 0.5),
        min_speech_duration_ms=_read_int(environment, "SILERO_VAD_MIN_SPEECH_MS", 250),
        min_silence_duration_ms=_read_int(environment, "SILERO_VAD_MIN_SILENCE_MS", 300),
        speech_pad_ms=_read_int(environment, "SILERO_VAD_SPEECH_PAD_MS", 100),
        max_segment_duration_ms=_read_int(environment, "SILERO_VAD_MAX_SEGMENT_MS", 30_000),
    )
    validate_vad_config(config)
    return config


def load_transcriber_config(environ: Mapping[str, str] | None = None) -> TranscriberConfig:
    """Load and validate settings required for local whisper.cpp transcription."""

    environment = _resolve_environment(environ)
    config = TranscriberConfig(
        executable=environment.get("WHISPER_CPP_EXECUTABLE", "whisper-cli").strip(),
        base_model_path=environment.get("WHISPER_BASE_MODEL_PATH", "").strip() or None,
        small_model_path=environment.get("WHISPER_SMALL_MODEL_PATH", "").strip() or None,
        timeout_seconds=_read_float(environment, "WHISPER_TIMEOUT_SECONDS", 120.0),
        language=environment.get("WHISPER_LANGUAGE", "en").strip().lower(),
        use_gpu=_read_bool(environment, "WHISPER_USE_GPU", False),
    )
    validate_transcriber_config(config)
    return config


def load_capture_config(environ: Mapping[str, str] | None = None) -> AppConfig:
    """Load only settings required for system audio capture."""

    environment = _resolve_environment(environ)
    config = AppConfig(
        log_level=environment.get("APP_LOG_LEVEL", "INFO").strip().upper(),
        audio_source=environment.get("AUDIO_SOURCE", "").strip() or None,
    )
    _validate_log_level(config.log_level)
    return config


def validate_config(config: AppConfig) -> None:
    """Raise a descriptive error when configuration contains unsupported values."""

    _validate_log_level(config.log_level)
    _validate_ollama_url(config.ollama_base_url)
    if not config.ollama_model:
        raise ValueError("OLLAMA_MODEL must not be empty")
    if not math.isfinite(config.ollama_timeout_seconds) or config.ollama_timeout_seconds <= 0:
        raise ValueError("OLLAMA_TIMEOUT_SECONDS must be a finite number greater than zero")
    if config.ollama_num_ctx <= 0:
        raise ValueError("OLLAMA_NUM_CTX must be greater than zero")
    if config.ollama_num_predict <= 0:
        raise ValueError("OLLAMA_NUM_PREDICT must be greater than zero")
    if not math.isfinite(config.ollama_temperature) or not 0 <= config.ollama_temperature <= 2:
        raise ValueError("OLLAMA_TEMPERATURE must be between 0 and 2")
    if not math.isfinite(config.ollama_top_p) or not 0 < config.ollama_top_p <= 1:
        raise ValueError("OLLAMA_TOP_P must be greater than zero and at most 1")


def _resolve_environment(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    if environ is not None:
        return environ

    dotenv_environment: dict[str, str] = {
        name: value
        for name, value in dotenv_values(Path.cwd() / ".env").items()
        if value is not None
    }
    dotenv_environment.update(os.environ)
    return dotenv_environment


def validate_vad_config(config: VadConfig) -> None:
    """Raise a descriptive error when VAD settings are unsupported."""

    if not config.model_path or not config.model_path.strip():
        raise ValueError("SILERO_VAD_MODEL_PATH must identify a local ONNX model file")
    if not math.isfinite(config.threshold) or not 0 < config.threshold <= 1:
        raise ValueError("SILERO_VAD_THRESHOLD must be greater than zero and at most 1")
    if config.min_speech_duration_ms <= 0:
        raise ValueError("SILERO_VAD_MIN_SPEECH_MS must be greater than zero")
    if config.min_silence_duration_ms <= 0:
        raise ValueError("SILERO_VAD_MIN_SILENCE_MS must be greater than zero")
    if not 0 <= config.speech_pad_ms <= 5_000:
        raise ValueError("SILERO_VAD_SPEECH_PAD_MS must be between 0 and 5000")
    if (
        config.max_segment_duration_ms <= config.min_speech_duration_ms + config.speech_pad_ms
        or config.max_segment_duration_ms < 32 + config.speech_pad_ms
        or config.max_segment_duration_ms > 300_000
    ):
        raise ValueError(
            "SILERO_VAD_MAX_SEGMENT_MS must exceed SILERO_VAD_MIN_SPEECH_MS plus "
            "SILERO_VAD_SPEECH_PAD_MS, cover one 32 ms inference frame plus padding, "
            "and be at most 300000"
        )


def validate_transcriber_config(config: TranscriberConfig) -> None:
    """Raise a descriptive error when whisper.cpp settings are unsupported."""

    if not config.executable.strip():
        raise ValueError("WHISPER_CPP_EXECUTABLE must not be empty")
    if not config.base_model_path or not config.base_model_path.strip():
        raise ValueError("WHISPER_BASE_MODEL_PATH must identify a local model file")
    if config.small_model_path is not None and not config.small_model_path.strip():
        raise ValueError("WHISPER_SMALL_MODEL_PATH must identify a local model file")
    if not math.isfinite(config.timeout_seconds) or config.timeout_seconds <= 0:
        raise ValueError("WHISPER_TIMEOUT_SECONDS must be a finite number greater than zero")
    language = config.language.strip().lower()
    if language != "auto" and language not in SUPPORTED_WHISPER_LANGUAGE_IDS:
        supported_ids = ", ".join(sorted(SUPPORTED_WHISPER_LANGUAGE_IDS))
        raise ValueError(
            f"WHISPER_LANGUAGE must be 'auto' or a supported whisper.cpp language ID: "
            f"{supported_ids}"
        )


def _validate_log_level(log_level: str) -> None:
    if log_level not in SUPPORTED_LOG_LEVELS:
        supported_levels = ", ".join(sorted(SUPPORTED_LOG_LEVELS))
        raise ValueError(f"APP_LOG_LEVEL must be one of: {supported_levels}")


def _read_int(environment: Mapping[str, str], name: str, default: int) -> int:
    try:
        return int(environment.get(name, str(default)))
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error


def _read_float(environment: Mapping[str, str], name: str, default: float) -> float:
    try:
        return float(environment.get(name, str(default)))
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error


def _read_bool(environment: Mapping[str, str], name: str, default: bool) -> bool:
    value = environment.get(name, str(default)).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} must be 'true' or 'false'")
    return value == "true"


def _validate_ollama_url(url: str) -> None:
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise ValueError("OLLAMA_BASE_URL must be a valid loopback HTTP URL") from error

    is_loopback = hostname == "localhost"
    if hostname is not None and not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            is_loopback = False

    if (
        parsed.scheme != "http"
        or not is_loopback
        or port == 0
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "OLLAMA_BASE_URL must be a loopback HTTP URL without a path or credentials"
        )
