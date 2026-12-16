"""Tests for the connection mid-failure paths."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from custom_components.openai_whisper_cloud.whisper_provider import custom_provider

from .conftest import TEST_TRANSCRIPTION

PCM_CHUNK = b"\x01\x02" * 16000

pytestmark = pytest.mark.usefixtures("socket_enabled")


async def fast_stream(chunks: int = 3) -> Any:
    """Produce audio immediately."""
    for _ in range(chunks):
        yield PCM_CHUNK


async def make_client(hass: Any, url: str, streaming: bool) -> Any:
    from custom_components.openai_whisper_cloud.client import (
        WhisperTranscriptionClient,
    )

    return WhisperTranscriptionClient(
        hass,
        custom_provider(url, "whisper-1"),
        api_key="k",
        model_name="whisper-1",
        temperature=0.0,
        streaming=streaming,
    )


async def test_response_read_failure_fails_transcription(
    hass: Any, transcription_server_factory: Any, caplog: Any
) -> None:
    """A connection that dies before the response body fails cleanly."""
    server = await transcription_server_factory([("abort", None)])
    client = await make_client(hass, server.url, streaming=False)
    assert (
        await client.transcribe(
            language=None,
            prompt="",
            channels=1,
            sample_rate=16000,
            stream=fast_stream(),
        )
        is None
    )
    assert "Error during transcription" in caplog.text


async def test_streamed_request_reset_mid_upload(
    hass: Any, transcription_server_factory: Any
) -> None:
    """A connection reset during the streamed upload is retried buffered."""
    server = await transcription_server_factory([("reset", None), (200, None)])
    client = await make_client(hass, server.url, streaming=True)
    assert (
        await client.transcribe(
            language=None,
            prompt="",
            channels=1,
            sample_rate=16000,
            stream=fast_stream(),
        )
        == TEST_TRANSCRIPTION
    )
    # the reset streamed attempt plus the buffered retry
    assert len(server.requests) == 2
    assert server.requests[0]["reset"] is True
    assert server.requests[1].get("file_field") == "file"
    # A transient connection reset must not disable streaming permanently.
    assert client._streaming_supported is None
    assert (
        await client.transcribe(
            language=None,
            prompt="",
            channels=1,
            sample_rate=16000,
            stream=fast_stream(),
        )
        == TEST_TRANSCRIPTION
    )
    assert server.requests[2]["chunked"] is True


async def test_streamed_error_response_cut_mid_body(
    hass: Any, transcription_server_factory: Any
) -> None:
    """A broken streamed error response still falls back without latching."""
    server = await transcription_server_factory([("abort_error", None), (200, None)])
    client = await make_client(hass, server.url, streaming=True)
    assert (
        await client.transcribe(
            language=None,
            prompt="",
            channels=1,
            sample_rate=16000,
            stream=fast_stream(),
        )
        == TEST_TRANSCRIPTION
    )
    assert client._streaming_supported is None


async def test_streamed_response_cut_mid_body(
    hass: Any, transcription_server_factory: Any
) -> None:
    """A response that dies mid-body is retried buffered."""
    server = await transcription_server_factory([("abort", None), (200, None)])
    client = await make_client(hass, server.url, streaming=True)
    assert (
        await client.transcribe(
            language=None,
            prompt="",
            channels=1,
            sample_rate=16000,
            stream=fast_stream(),
        )
        == TEST_TRANSCRIPTION
    )
    assert len(server.requests) == 2


async def test_streamed_response_deadline_excludes_audio_capture(
    hass: Any,
    transcription_server_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long capture is allowed, but post-capture processing has a hard deadline."""
    import custom_components.openai_whisper_cloud.client as client_mod

    async def slow_stream() -> Any:
        for _ in range(2):
            await asyncio.sleep(0.03)
            yield PCM_CHUNK

    server = await transcription_server_factory([(200, None)])
    server.delay = 0.05
    monkeypatch.setattr(client_mod, "TRANSCRIPTION_TIMEOUT", 0.02)
    client = await make_client(hass, server.url, streaming=True)
    assert (
        await client.transcribe(
            language=None,
            prompt="",
            channels=1,
            sample_rate=16000,
            stream=slow_stream(),
        )
        == TEST_TRANSCRIPTION
    )
    # The streamed response exceeded the post-capture deadline, so the complete
    # recording was retried buffered. The capture itself was not cut off.
    assert len(server.requests) == 2
    assert server.requests[0]["audio"][44:] == PCM_CHUNK * 2
    assert server.requests[1]["audio"][44:] == PCM_CHUNK * 2
