"""Tests for the provider definitions."""

from custom_components.openai_whisper_cloud.const import (
    MAX_AUDIO_SIZE_BYTES,
    MIMO_MAX_AUDIO_BYTES,
    MIMO_MAX_ENCODED_AUDIO_BYTES,
    WAV_HEADER_SIZE_BYTES,
)
from custom_components.openai_whisper_cloud.whisper_provider import (
    COHERE_ASR_LANGUAGES,
    LEGACY_SOURCE_KEYS,
    MIMO_ASR_LANGUAGES,
    MISTRAL_ASR_LANGUAGES,
    PROVIDERS,
    ApiStyle,
    LanguageParameter,
    PromptParameter,
    WhisperProvider,
    custom_provider,
    get_provider,
    resolve_transcription_url,
)


def test_resolve_transcription_url_bare_host() -> None:
    """A bare host gets the standard endpoint appended."""
    assert (
        resolve_transcription_url("https://host")
        == "https://host/v1/audio/transcriptions"
    )


def test_resolve_transcription_url_versioned() -> None:
    """A versioned base only gets the audio path appended."""
    assert (
        resolve_transcription_url("https://host/v1")
        == "https://host/v1/audio/transcriptions"
    )


def test_resolve_transcription_url_full_path() -> None:
    """A URL that already has a path is used as-is."""
    assert (
        resolve_transcription_url("https://host/any/prefix/v1/audio/transcriptions")
        == "https://host/any/prefix/v1/audio/transcriptions"
    )
    assert resolve_transcription_url("http://host:8000/asr") == "http://host:8000/asr"


def test_resolve_transcription_url_strips_whitespace_and_slashes() -> None:
    """Whitespace and trailing slashes are normalized away."""
    assert (
        resolve_transcription_url("  https://host/v1/  ")
        == "https://host/v1/audio/transcriptions"
    )


def test_resolve_transcription_url_preserves_query() -> None:
    """Appending endpoint paths does not corrupt query parameters."""
    assert resolve_transcription_url("https://host?token=abc") == (
        "https://host/v1/audio/transcriptions?token=abc"
    )
    assert resolve_transcription_url(" https://host/v1/?token=abc ") == (
        "https://host/v1/audio/transcriptions?token=abc"
    )


def test_custom_provider_defaults() -> None:
    """The custom provider keeps URL, model and multipart field."""
    provider = custom_provider("https://example.com", "my-model")
    assert provider.key == "custom"
    assert provider.custom is True
    assert provider.name == "Custom"
    assert provider.default_model == "my-model"
    assert provider.multipart_file_field == "file"
    assert provider.transcription_url == "https://example.com/v1/audio/transcriptions"
    assert provider.api_style == ApiStyle.TRANSCRIPTIONS


def test_custom_provider_file_field() -> None:
    """An explicit multipart field is used, empty falls back to file."""
    assert (
        custom_provider("https://h", "m", file_field="audio_file").multipart_file_field
        == "audio_file"
    )
    assert (
        custom_provider("https://h", "m", file_field="").multipart_file_field == "file"
    )


def test_custom_provider_known_and_legacy_models() -> None:
    """Custom endpoints inherit languages but keep the generic request dialect."""
    current = custom_provider("https://h", "voxtral-mini-transcribe-3")
    assert current.models[0].languages == MISTRAL_ASR_LANGUAGES
    assert current.prompt_parameter is PromptParameter.PROMPT
    assert current.supports_response_format is True
    assert current.supports_streaming is True

    legacy = custom_provider("https://h", "voxtral-mini-latest")
    assert legacy.models[0].languages == [
        "en",
        "fr",
        "de",
        "es",
        "it",
        "pt",
        "nl",
        "hi",
        "ar",
    ]


def test_get_provider_known_and_unknown() -> None:
    """Known keys resolve; unknown keys fall back to OpenAI."""
    assert get_provider("openai").name == "OpenAI"
    assert get_provider("groqcloud").name == "GroqCloud"
    assert get_provider("xiaomimimo").name == "Xiaomi MiMo"
    assert get_provider("does-not-exist").key == "openai"


def test_get_model_exact_match() -> None:
    """The requested model is returned when it exists."""
    provider = get_provider("openai")
    assert provider.get_model("whisper-1").name == "whisper-1"


def test_get_model_fallbacks() -> None:
    """Unknown models fall back to the first model, then to whisper-1."""
    provider = get_provider("groqcloud")
    assert provider.get_model("not-a-model").name == "whisper-large-v3"
    empty = WhisperProvider(key="x", name="X")
    assert empty.get_model(None).name == "whisper-1"
    # no known models: the requested name is kept (custom free-text models)
    assert empty.get_model("anything").name == "anything"


def test_provider_registry_sanity() -> None:
    """Every provider is uniquely keyed and fully configured."""
    assert list(PROVIDERS) == [
        "openai",
        "groqcloud",
        "mistral",
        "cohere",
        "xiaomimimo",
        "custom",
    ]
    for key, provider in PROVIDERS.items():
        assert provider.key == key
        if not provider.custom:
            assert provider.base_url.startswith("https://")
            assert provider.models
            assert provider.default_model in [m.name for m in provider.models]
            assert provider.transcription_url == (
                f"{provider.base_url}{provider.transcription_path}"
            )
    # the legacy migration mapping must never change order
    assert LEGACY_SOURCE_KEYS == ("openai", "groqcloud", "mistral", "cohere")


def test_openai_provider_models() -> None:
    """The OpenAI provider exposes the expected models and defaults."""
    provider = get_provider("openai")
    assert [m.name for m in provider.models] == [
        "whisper-1",
        "gpt-4o-transcribe",
        "gpt-4o-mini-transcribe",
        "gpt-transcribe",
    ]
    assert provider.default_model == "gpt-4o-mini-transcribe"
    gpt_transcribe = provider.get_model("gpt-transcribe")
    assert gpt_transcribe.language_parameter is LanguageParameter.LANGUAGE_LIST
    assert gpt_transcribe.supports_regional_language_codes is True
    assert all(
        model.language_parameter is LanguageParameter.SINGLE_LANGUAGE
        and not model.supports_regional_language_codes
        for model in provider.models
        if model.name != "gpt-transcribe"
    )
    assert provider.supports_streaming is True
    assert provider.max_audio_bytes == MAX_AUDIO_SIZE_BYTES
    assert MAX_AUDIO_SIZE_BYTES == int(24.5 * 1024 * 1024)


def test_mistral_provider_models() -> None:
    """Mistral exposes the Voxtral 3 models and file-transcription contract."""
    provider = get_provider("mistral")
    assert [model.name for model in provider.models] == [
        "voxtral-mini-transcribe-3",
        "voxtral-small-transcribe-3",
    ]
    assert provider.default_model == "voxtral-mini-transcribe-3"
    assert provider.get_model("voxtral-mini-latest").name == (
        "voxtral-mini-transcribe-3"
    )
    assert provider.prompt_parameter is PromptParameter.CONTEXT_BIAS
    assert provider.supports_temperature is True
    assert provider.supports_response_format is False
    assert provider.supports_streaming is False
    assert provider.supports_prompt is True
    assert len(MISTRAL_ASR_LANGUAGES) == 53
    assert len(set(MISTRAL_ASR_LANGUAGES)) == 53
    assert all(model.languages == MISTRAL_ASR_LANGUAGES for model in provider.models)


def test_cohere_provider_capabilities() -> None:
    """Cohere uses the v2 API and declares its required language contract."""
    provider = get_provider("cohere")
    assert provider.transcription_path == "/v2/audio/transcriptions"
    assert provider.supports_temperature is False
    assert provider.supports_prompt is False
    assert provider.supports_response_format is False
    assert provider.supports_streaming is False
    assert provider.requires_language is True
    assert provider.models[0].languages == COHERE_ASR_LANGUAGES
    assert set(provider.models[0].languages) == {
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
    }


def test_mimo_provider_capabilities() -> None:
    """MiMo serves ASR through chat completions with a tighter size cap."""
    provider = get_provider("xiaomimimo")
    model = provider.get_model(None)
    assert model.name == "mimo-v2.5-asr"
    assert model.languages == MIMO_ASR_LANGUAGES
    assert (
        provider.transcription_url == "https://api.xiaomimimo.com/v1/chat/completions"
    )
    assert provider.api_style == ApiStyle.CHAT_COMPLETIONS
    assert provider.list_models_only is True
    assert provider.supports_temperature is False
    assert provider.supports_prompt is False
    assert provider.supports_response_format is False
    assert provider.supports_streaming is False
    # The raw PCM cap leaves room for the WAV header in the encoded limit.
    assert provider.max_audio_bytes == MIMO_MAX_AUDIO_BYTES
    assert provider.max_audio_bytes < MAX_AUDIO_SIZE_BYTES


def test_mimo_size_cap_includes_wav_header_and_base64_padding() -> None:
    """The largest accepted PCM stream fits exactly in MiMo's encoded cap."""
    wav_size = MIMO_MAX_AUDIO_BYTES + WAV_HEADER_SIZE_BYTES
    encoded_size = 4 * ((wav_size + 2) // 3)
    assert encoded_size == MIMO_MAX_ENCODED_AUDIO_BYTES
    next_wav_size = wav_size + 1
    assert 4 * ((next_wav_size + 2) // 3) > MIMO_MAX_ENCODED_AUDIO_BYTES
