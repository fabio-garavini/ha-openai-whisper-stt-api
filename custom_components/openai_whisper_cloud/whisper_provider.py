"""Providers for the OpenAI Whisper Cloud integration."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Final
from urllib.parse import urlsplit, urlunsplit

from .const import MAX_AUDIO_SIZE_BYTES, MIMO_MAX_AUDIO_BYTES, SUPPORTED_LANGUAGES


class ApiStyle(str, Enum):
    """Request style of a provider's speech recognition endpoint."""

    # OpenAI compatible /v1/audio/transcriptions with a multipart form.
    TRANSCRIPTIONS = "transcriptions"
    # OpenAI compatible chat completions with the audio as a base64
    # encoded input_audio content part (e.g. Xiaomi MiMo).
    CHAT_COMPLETIONS = "chat_completions"


class LanguageParameter(str, Enum):
    """Multipart parameter used to send language hints."""

    SINGLE_LANGUAGE = "language"
    LANGUAGE_LIST = "languages[]"


@dataclass(frozen=True)
class WhisperModel:
    """A single transcription model exposed by a provider."""

    name: str
    languages: list[str] = field(default_factory=lambda: list(SUPPORTED_LANGUAGES))
    language_parameter: LanguageParameter = LanguageParameter.SINGLE_LANGUAGE
    supports_regional_language_codes: bool = False

    def resolve_language(self, language: str | None) -> str | None:
        """Resolve a Home Assistant language tag to a provider language hint.

        Models default to a base ISO-639-1 code. Models that explicitly
        support regional codes retain them when declared in ``languages``.
        An unsupported language returns ``None`` for automatic detection or
        provider-specific required-language handling.
        """
        if not language:
            return None
        lang = language.lower()
        if self.supports_regional_language_codes and lang in self.languages:
            return lang
        base = lang.split("-", 1)[0]
        if base in self.languages:
            return base
        if lang in self.languages:
            return lang
        return None


@dataclass(frozen=True)
class WhisperProvider:
    """An OpenAI-compatible transcription API provider."""

    key: str
    name: str
    base_url: str = ""
    models: tuple[WhisperModel, ...] = ()
    default_model: str = ""
    transcription_path: str = "/v1/audio/transcriptions"
    api_style: ApiStyle = ApiStyle.TRANSCRIPTIONS
    supports_temperature: bool = True
    supports_prompt: bool = True
    supports_response_format: bool = True
    supports_streaming: bool = True
    multipart_file_field: str = "file"
    # Largest accepted audio payload in bytes.
    max_audio_bytes: int = MAX_AUDIO_SIZE_BYTES
    # Providers without a GET /v1/models/{id} endpoint; the config flow
    # validates the model against the GET /v1/models list instead.
    list_models_only: bool = False
    # Providers whose transcription endpoint requires a language and cannot
    # fall back to automatic language detection.
    requires_language: bool = False
    custom: bool = False

    @property
    def transcription_url(self) -> str:
        """Return the full URL of the transcription endpoint."""
        if self.custom:
            return resolve_transcription_url(self.base_url)
        return f"{self.base_url.rstrip('/')}{self.transcription_path}"

    def get_model(self, name: str | None) -> WhisperModel:
        """Return the model matching name, falling back to the provider default."""
        for model in self.models:
            if model.name == name:
                return model
        if self.models:
            return next(
                model for model in self.models if model.name == self.default_model
            )
        return WhisperModel(name or "whisper-1")


def normalize_base_url(base_url: str) -> str:
    """Strip surrounding whitespace and trailing slashes without breaking queries."""
    parts = urlsplit(base_url.strip())
    return urlunsplit(parts._replace(path=parts.path.rstrip("/")))


def resolve_transcription_url(base_url: str) -> str:
    """Resolve the transcription endpoint from a user supplied URL.

    Rules are intentionally predictable:
      - no path (``https://host``)            -> ``https://host/v1/audio/transcriptions``
      - versioned base (``https://host/v1``)  -> ``https://host/v1/audio/transcriptions``
      - anything else (any URL that already includes a path) -> used as-is,
        e.g. ``https://host/any/prefix/v1/audio/transcriptions`` or
        ``http://host:8000/asr`` (whisper-asr-webservice)

    Query parameters are preserved when paths are appended.
    """
    url = normalize_base_url(base_url)
    parts = urlsplit(url)
    path = parts.path
    if not path:
        path = "/v1/audio/transcriptions"
    elif re.search(r"/v\d+$", path):
        path = f"{path}/audio/transcriptions"
    return urlunsplit(parts._replace(path=path))


def custom_provider(
    base_url: str, model_name: str, file_field: str = "file"
) -> WhisperProvider:
    """Build a provider instance for a user defined OpenAI-compatible endpoint.

    ``file_field`` allows overriding the multipart field name used to upload
    the audio (e.g. ``audio_file`` for whisper-asr-webservice).
    """
    return WhisperProvider(
        key="custom",
        name="Custom",
        base_url=base_url,
        models=(get_known_model(model_name),),
        default_model=model_name,
        multipart_file_field=file_field or "file",
        custom=True,
    )


def get_provider(key: str) -> WhisperProvider:
    """Return a provider by key, raising ``KeyError`` for unknown keys."""
    return PROVIDERS[key]


# Cohere Transcribe requires one of these ISO-639-1 languages and does not
# support automatic language detection on the configured first-gen model.
COHERE_ASR_LANGUAGES: Final = [
    "en",
    "de",
    "fr",
    "it",
    "es",
    "pt",
    "el",
    "nl",
    "pl",
    "vi",
    "zh",
    "ar",
    "ja",
    "ko",
]

# MiMo recognizes Chinese and English. The API language parameter only
# accepts "zh"/"en"/"auto"; the Chinese regional variants are declared so
# Home Assistant pipelines in those locales pass the metadata check, and
# the client folds them down to "zh" when building the request.
MIMO_ASR_LANGUAGES: Final = [
    "en",
    "zh",
    "zh-cn",
    "zh-tw",
    "zh-hk",
    "zh-hans",
    "zh-hant",
]

PROVIDERS: Final[dict[str, WhisperProvider]] = {
    provider.key: provider
    for provider in (
        WhisperProvider(
            key="openai",
            name="OpenAI",
            base_url="https://api.openai.com",
            models=(
                WhisperModel("whisper-1"),
                WhisperModel("gpt-4o-transcribe"),
                WhisperModel("gpt-4o-mini-transcribe"),
                WhisperModel(
                    "gpt-transcribe",
                    language_parameter=LanguageParameter.LANGUAGE_LIST,
                    supports_regional_language_codes=True,
                ),
            ),
            default_model="gpt-transcribe",
        ),
        WhisperProvider(
            key="groqcloud",
            name="GroqCloud",
            base_url="https://api.groq.com/openai",
            models=(
                WhisperModel("whisper-large-v3"),
                WhisperModel("whisper-large-v3-turbo"),
            ),
            default_model="whisper-large-v3-turbo",
        ),
        WhisperProvider(
            key="mistral",
            name="Mistral AI",
            base_url="https://api.mistral.ai",
            models=(
                WhisperModel(
                    "voxtral-mini-latest",
                    languages=["en", "fr", "de", "es", "it", "pt", "nl", "hi", "ar"],
                ),
            ),
            default_model="voxtral-mini-latest",
            supports_response_format=False,
        ),
        WhisperProvider(
            key="cohere",
            name="Cohere",
            base_url="https://api.cohere.com",
            models=(
                WhisperModel(
                    "cohere-transcribe-03-2026",
                    languages=COHERE_ASR_LANGUAGES,
                ),
            ),
            default_model="cohere-transcribe-03-2026",
            transcription_path="/v2/audio/transcriptions",
            supports_temperature=True,
            supports_prompt=False,
            supports_response_format=False,
            supports_streaming=False,
            requires_language=True,
        ),
        WhisperProvider(
            key="xiaomimimo",
            name="Xiaomi MiMo",
            base_url="https://api.xiaomimimo.com",
            models=(
                WhisperModel(
                    "mimo-v2.5-asr",
                    languages=MIMO_ASR_LANGUAGES,
                ),
            ),
            default_model="mimo-v2.5-asr",
            transcription_path="/v1/chat/completions",
            api_style=ApiStyle.CHAT_COMPLETIONS,
            supports_temperature=False,
            supports_prompt=False,
            supports_response_format=False,
            supports_streaming=False,
            max_audio_bytes=MIMO_MAX_AUDIO_BYTES,
            list_models_only=True,
        ),
        WhisperProvider(key="custom", name="Custom", custom=True),
    )
}


def get_known_model(name: str) -> WhisperModel:
    """Return capabilities for a known model, including on custom endpoints."""
    for provider in PROVIDERS.values():
        for model in provider.models:
            if model.name == name:
                return model
    return WhisperModel(name)


# Mapping of the legacy integer CONF_SOURCE indexes (config entry version <= 1)
# to provider keys. Order must never change: migrations depend on it.
LEGACY_SOURCE_KEYS: Final = ("openai", "groqcloud", "mistral", "cohere")
