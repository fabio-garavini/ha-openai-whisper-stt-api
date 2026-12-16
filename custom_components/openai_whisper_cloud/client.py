"""HTTP client for OpenAI-compatible speech-to-text endpoints.

The client implements two upload strategies:

* **Streaming**: the audio is uploaded while it is still being recorded.
  The PCM samples are piped into a WAV container whose sizes are set to the
  "unknown" value (``0xFFFFFFFF``), which is what ffmpeg itself writes when
  streaming WAV to a non-seekable output and what every ffmpeg based server
  accepts. Uploading during capture removes the whole upload time from the
  end-to-end latency, which matters most on slow uplinks.

* **Buffered**: the audio is collected, wrapped into a WAV container with
  exact sizes and uploaded with a known content length. This is the most
  compatible path and is always used as a fallback: if a provider rejects a
  streamed request, the audio captured so far is completed from the stream
  and retried buffered, and streaming is latched off for the lifetime of
  the entity so the failed attempt is not repeated on every request.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import struct
import sys
import uuid
from collections.abc import AsyncIterable, AsyncIterator
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Final
from urllib.parse import urlsplit, urlunsplit

import aiohttp
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .const import (
    REQUEST_TIMEOUT,
    TRANSCRIPTION_TIMEOUT,
)
from .whisper_provider import ApiStyle, WhisperProvider

_LOGGER = logging.getLogger(__name__)

# Statuses worth one retry: rate limiting and transient server errors.
RETRYABLE_STATUSES: Final = frozenset({429, 500, 502, 503, 504})
# Authentication, throttling, and server failures say nothing about whether an
# endpoint accepts chunked uploads. Only these rejections can teach us that.
STREAMING_INCOMPATIBILITY_STATUSES: Final = frozenset({400, 404, 405, 411, 415, 422})
RETRY_DELAY: Final = 1.0
# Maximum time a retry may add to a transcription's latency. Longer server
# delays are reported to the caller instead of being clamped or awaited.
RETRY_DELAY_MAX: Final = 5.0

# Transcriptions are small textual responses. A hard bound prevents a broken or
# hostile endpoint from making the integration buffer an unlimited body.
MAX_RESPONSE_BODY_BYTES: Final = 1024 * 1024

# Only known audio field names may be learned from a FastAPI validation error.
# In particular, missing model/language/task fields must never replace the file
# field and turn the next request into an audio-less form upload.
MULTIPART_FILE_FIELDS: Final = frozenset({"file", "audio_file", "audio", "data"})

# The buffered request starts after the recording is complete, so the whole
# timeout can be spent on upload plus processing.
BUFFERED_TIMEOUT: Final = aiohttp.ClientTimeout(total=TRANSCRIPTION_TIMEOUT)
# The streamed request spans the recording, which can take arbitrarily long;
# only a stalled connection (connect or a silent server) trips a timeout.
STREAMED_TIMEOUT: Final = aiohttp.ClientTimeout(
    total=None, connect=REQUEST_TIMEOUT, sock_read=TRANSCRIPTION_TIMEOUT
)

# RIFF/data sizes used for WAVs of unknown length, as written by ffmpeg
# when the output is not seekable.
UNKNOWN_SIZE: Final = 0xFFFFFFFF


class AudioTooLargeError(Exception):
    """Raised when the audio stream exceeds the maximum upload size."""


class ResponseTooLargeError(aiohttp.ClientError):
    """Raised when a transcription response exceeds the body size limit."""


def sanitize_url(url: str) -> str:
    """Remove credentials, query parameters, and fragments before logging."""
    parts = urlsplit(url)
    # Keep the original host/port spelling (including IPv6 brackets), dropping
    # anything before the last '@' in the authority's optional userinfo.
    netloc = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit(parts._replace(netloc=netloc, query="", fragment=""))


def wav_header(channels: int, sample_rate: int, data_size: int) -> bytes:
    """Build a canonical 44 byte PCM WAV header for 16 bit samples."""
    block_align = channels * 2
    byte_rate = sample_rate * block_align
    riff_size = UNKNOWN_SIZE if data_size == UNKNOWN_SIZE else 36 + data_size
    return (
        b"RIFF"
        + struct.pack("<I", riff_size)
        + b"WAVE"
        + b"fmt "
        + struct.pack(
            "<IHHIIHH", 16, 1, channels, sample_rate, byte_rate, block_align, 16
        )
        + b"data"
        + struct.pack("<I", data_size)
    )


def encode_wav(data: bytes, channels: int, sample_rate: int) -> bytes:
    """Wrap raw PCM samples into a WAV container with exact sizes."""
    return wav_header(channels, sample_rate, len(data)) + data


def missing_multipart_field(body: str) -> str | None:
    """Extract the expected multipart field name from a FastAPI 422 error body.

    Servers like whisper-asr-webservice answer with e.g.
    ``{"detail":[{"loc":["body","audio_file"],"type":"value_error.missing"}]}``
    when the audio is uploaded under the wrong multipart field name.
    """
    try:
        detail = json.loads(body).get("detail")
    except (ValueError, AttributeError):
        return None
    if not isinstance(detail, list):
        return None
    for item in detail:
        if not isinstance(item, dict):
            continue
        loc = item.get("loc")
        if not (isinstance(loc, list) and len(loc) >= 2 and loc[0] == "body"):
            continue
        error_type = str(item.get("type", ""))
        message = str(item.get("msg", "")).lower()
        if error_type.endswith("missing") or "required" in message:
            name = loc[-1]
            if isinstance(name, str) and name in MULTIPART_FILE_FIELDS:
                return name
    return None


class WhisperTranscriptionClient:
    """Send transcription requests to an OpenAI-compatible endpoint."""

    def __init__(
        self,
        hass: HomeAssistant,
        provider: WhisperProvider,
        *,
        api_key: str,
        model_name: str,
        temperature: float,
        streaming: bool,
    ) -> None:
        """Initialize the client.

        ``streaming`` is the user preference; whether it is actually used is
        also gated by the provider capability and by what previous requests
        taught us (``_streaming_supported``).
        """
        self._hass = hass
        self._provider = provider
        self._session = async_get_clientsession(hass)
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._model = provider.get_model(model_name)
        self._temperature = temperature
        self._streaming = streaming
        # Runtime knowledge, learned from responses:
        self._streaming_supported: bool | None = None
        self._file_field = provider.multipart_file_field

    async def transcribe(
        self,
        *,
        language: str | None,
        prompt: str,
        channels: int,
        sample_rate: int,
        stream: AsyncIterable[bytes],
    ) -> str | None:
        """Transcribe audio from a stream, returning the text or None."""
        try:
            if self._provider.requires_language and not language:
                _LOGGER.error(
                    "%s requires a supported input language",
                    self._provider.name,
                )
                return None
            if self._streaming_enabled():
                chunks: list[bytes] = []
                audio_queue: asyncio.Queue[bytes | BaseException | None] = (
                    asyncio.Queue()
                )
                # aiohttp may close its request writer as soon as an early
                # response arrives. Capture independently so that cannot close
                # the caller's audio generator and truncate a buffered retry.
                capture_task = asyncio.create_task(
                    self._capture_stream(stream, chunks, audio_queue)
                )
                try:
                    field_before = self._file_field
                    (
                        text,
                        streaming_rejected,
                        retry_delay,
                    ) = await self._transcribe_streamed(
                        language=language,
                        prompt=prompt,
                        channels=channels,
                        sample_rate=sample_rate,
                        audio_queue=audio_queue,
                    )
                    if text is not None:
                        return text
                    if retry_delay is not None and retry_delay > RETRY_DELAY_MAX:
                        _LOGGER.info(
                            "Not retrying streamed transcription: server delay "
                            "%.1fs exceeds the %.1fs latency budget",
                            retry_delay,
                            RETRY_DELAY_MAX,
                        )
                        return None
                    await capture_task
                    if retry_delay is not None:
                        # For a streamed attempt, the buffered fallback is also its
                        # one retry. Finish capture first, then honor Retry-After.
                        if retry_delay:
                            _LOGGER.info(
                                "Retrying streamed transcription as buffered in %.1fs",
                                retry_delay,
                            )
                            await asyncio.sleep(retry_delay)
                    _LOGGER.debug("Falling back to a buffered upload")
                    text = await self._transcribe_buffered(
                        chunks,
                        language=language,
                        prompt=prompt,
                        channels=channels,
                        sample_rate=sample_rate,
                    )
                    if (
                        text is not None
                        and streaming_rejected
                        and self._file_field == field_before
                    ):
                        # Latch only after an HTTP rejection followed by a working
                        # buffered request. A transient network failure says
                        # nothing about the provider's streaming capability.
                        # A learned multipart field also deserves another try.
                        self._disable_streaming()
                    return text
                finally:
                    if not capture_task.done():
                        capture_task.cancel()
                    await asyncio.gather(capture_task, return_exceptions=True)

            chunks = await self._collect(stream, [])
            return await self._transcribe_buffered(
                chunks,
                language=language,
                prompt=prompt,
                channels=channels,
                sample_rate=sample_rate,
            )
        except AudioTooLargeError:
            _LOGGER.error(
                "Audio stream exceeds the maximum allowed size of %.1f MB",
                self._provider.max_audio_bytes / (1024 * 1024),
            )
            return None
        except (TimeoutError, aiohttp.ClientError) as err:
            # Unexpected network failure (e.g. the connection dropped while
            # reading the response); the specific paths log their own errors.
            _LOGGER.error("Error during transcription (%s)", type(err).__name__)
            return None

    async def _transcribe_streamed(
        self,
        *,
        language: str | None,
        prompt: str,
        channels: int,
        sample_rate: int,
        audio_queue: asyncio.Queue[bytes | BaseException | None],
    ) -> tuple[str | None, bool, float | None]:
        """Upload audio during capture and describe any required fallback.

        Audio arrives through an independently populated queue so an early
        response cannot stop capture needed by a buffered retry. The second
        return value identifies only established streaming incompatibilities;
        the third is the server-requested delay for a transient-error fallback.
        """
        boundary = uuid.uuid4().hex
        headers = {
            **self._headers,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        }
        preamble = self._multipart_preamble(boundary, language, prompt)
        preamble += wav_header(channels, sample_rate, UNKNOWN_SIZE)
        # The CRLF is the delimiter of the audio part; it must not be
        # part of the audio data.
        tail = f"\r\n--{boundary}--\r\n".encode()
        loop = asyncio.get_running_loop()
        upload_complete = asyncio.Event()
        response_deadline: float | None = None

        async def body() -> AsyncIterator[bytes]:
            nonlocal response_deadline
            yield preamble
            while (item := await audio_queue.get()) is not None:
                if isinstance(item, BaseException):
                    raise item
                yield item
            yield tail
            # Audio capture has no total timeout. Once it ends, however, the
            # response headers and body share one absolute processing deadline.
            response_deadline = loop.time() + TRANSCRIPTION_TIMEOUT
            upload_complete.set()

        _LOGGER.debug(
            "Streaming audio to %s", sanitize_url(self._provider.transcription_url)
        )
        response: aiohttp.ClientResponse | None = None
        completed_responses: list[aiohttp.ClientResponse] = []

        async def post_and_remember_response() -> aiohttp.ClientResponse:
            """Retain the response before the task can enter a cancelled state."""
            completed = await self._session.post(
                self._provider.transcription_url,
                data=body(),
                headers=headers,
                timeout=STREAMED_TIMEOUT,
            )
            completed_responses.append(completed)
            return completed

        response_task = asyncio.create_task(post_and_remember_response())
        upload_task = asyncio.create_task(upload_complete.wait())
        try:
            done, _ = await asyncio.wait(
                (response_task, upload_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if response_task in done:
                response = await response_task
            else:
                assert response_deadline is not None
                async with asyncio.timeout_at(response_deadline):
                    response = await response_task
        except (TimeoutError, aiohttp.ClientError) as err:
            _LOGGER.debug("Streamed upload failed (%s)", type(err).__name__)
            return None, False, None
        finally:
            upload_task.cancel()
            if not response_task.done():
                response_task.cancel()
            try:
                await asyncio.gather(response_task, upload_task, return_exceptions=True)
            finally:
                if response is None and completed_responses:
                    # Cancellation can arrive after the task completes but before
                    # its result is assigned above. Do not leak that response even
                    # if the task itself has since entered the cancelled state.
                    completed_responses[0].release()
                elif response is not None and sys.exc_info()[0] is not None:
                    # The response may also be assigned before cancellation is
                    # delivered during cleanup, in which case it is not processed.
                    response.release()

        assert response is not None
        if response_deadline is None:
            # A server can respond before consuming the entire upload. Its
            # response phase starts no later than receipt of the headers.
            response_deadline = loop.time() + TRANSCRIPTION_TIMEOUT
        if response.status != 200:
            try:
                error_body = await self._read_response_body(
                    response, deadline=response_deadline
                )
            except (TimeoutError, aiohttp.ClientError) as err:
                _LOGGER.debug(
                    "Failed to read the streamed error response (%s)",
                    type(err).__name__,
                )
                return None, False, None
            _LOGGER.debug(
                "Streamed upload rejected with status %d: %s",
                response.status,
                error_body[:300],
            )
            if response.status == 422 and (
                missing := missing_multipart_field(error_body)
            ):
                self._learn_file_field(missing)
            retry_delay = (
                self._retry_delay(response)
                if response.status in RETRYABLE_STATUSES
                else None
            )
            return (
                None,
                response.status in STREAMING_INCOMPATIBILITY_STATUSES,
                retry_delay,
            )
        try:
            return (
                await self._parse_response(response, deadline=response_deadline),
                False,
                None,
            )
        except (TimeoutError, aiohttp.ClientError) as err:
            # The connection died while reading the response; fall back to
            # a buffered retry.
            _LOGGER.debug(
                "Failed to read the streamed response (%s)", type(err).__name__
            )
            return None, False, None

    async def _transcribe_buffered(
        self,
        chunks: list[bytes],
        *,
        language: str | None,
        prompt: str,
        channels: int,
        sample_rate: int,
    ) -> str | None:
        """Upload the complete audio with a known content length."""
        if not chunks:
            _LOGGER.error("No audio data received")
            return None

        wav_data = await self._hass.async_add_executor_job(
            encode_wav, b"".join(chunks), channels, sample_rate
        )
        _LOGGER.debug("Encoded %.2f MB of audio to WAV", len(wav_data) / (1024 * 1024))

        try:
            response, error_body = await self._post_with_retries(
                wav_data, language=language, prompt=prompt
            )
        except (TimeoutError, aiohttp.ClientError) as err:
            _LOGGER.error("Error during transcription (%s)", type(err).__name__)
            return None

        if response.status != 200:
            if error_body is None:
                error_body = await self._read_response_body(response)
            _LOGGER.error(
                "Transcription request failed with status %d: %s",
                response.status,
                error_body[:500],
            )
            return None
        return await self._parse_response(response)

    async def _post_with_retries(
        self, wav_data: bytes, *, language: str | None, prompt: str
    ) -> tuple[aiohttp.ClientResponse, str | None]:
        """Post the buffered request, retrying once on recoverable responses.

        Two cases are worth a retry: a 422 that names the multipart field
        the server expects (learned and used from then on), and rate
        limiting or transient server errors (honoring Retry-After). The
        request is rebuilt for every attempt so a learned multipart field
        name takes effect on the retry.
        """
        response: aiohttp.ClientResponse | None = None
        error_body: str | None = None
        for attempt in (1, 2):  # pragma: no branch - attempt two always breaks
            error_body = None
            request_kwargs = await self._prepare_request(
                wav_data, language=language, prompt=prompt
            )
            response = await self._session.post(
                self._provider.transcription_url,
                headers=self._headers,
                timeout=BUFFERED_TIMEOUT,
                **request_kwargs,
            )
            if attempt == 2:
                break
            if response.status == 422:
                error_body = await self._read_response_body(response)
                missing = missing_multipart_field(error_body)
                if missing and missing != self._file_field:
                    self._learn_file_field(missing)
                    continue
            if response.status in RETRYABLE_STATUSES:
                delay = self._retry_delay(response)
                if delay > RETRY_DELAY_MAX:
                    _LOGGER.info(
                        "Not retrying transcription after status %d: server delay "
                        "%.1fs exceeds the %.1fs latency budget",
                        response.status,
                        delay,
                        RETRY_DELAY_MAX,
                    )
                    break
                # Do not hold an unread connection while waiting to retry.
                response.release()
                _LOGGER.info(
                    "Transcription endpoint returned %d, retrying in %.1fs",
                    response.status,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            break
        assert response is not None
        return response, error_body

    async def _prepare_request(
        self, wav_data: bytes, *, language: str | None, prompt: str
    ) -> dict[str, Any]:
        """Build the POST keyword arguments for a transcription request.

        Multipart providers receive a form; chat completions providers
        receive a JSON body with the audio as a base64 encoded data URL.
        """
        if self._provider.api_style == ApiStyle.CHAT_COMPLETIONS:
            audio_b64 = await self._hass.async_add_executor_job(
                base64.b64encode, wav_data
            )
            return {"json": self._build_chat_payload(audio_b64.decode(), language)}
        return {"data": self._build_form(wav_data, language, prompt)}

    def _build_chat_payload(
        self, audio_b64: str, language: str | None
    ) -> dict[str, Any]:
        """Build a chat completions request for providers like Xiaomi MiMo."""
        payload: dict[str, Any] = {
            "model": self._model.name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": f"data:audio/wav;base64,{audio_b64}",
                                "format": "wav",
                            },
                        }
                    ],
                }
            ],
        }
        # The API only accepts "zh" and "en"; anything else (including no
        # language at all) is left to the automatic detection, which is the
        # documented default when the option is omitted.
        if language and (base := language.split("-")[0]) in ("zh", "en"):
            payload["asr_options"] = {"language": base}
        return payload

    def _build_form(
        self, wav_data: bytes, language: str | None, prompt: str
    ) -> aiohttp.FormData:
        """Build the multipart form for a buffered transcription request."""
        form = aiohttp.FormData()
        for name, value in self._form_fields(language, prompt):
            form.add_field(name, value)
        form.add_field(
            self._file_field,
            wav_data,
            filename="audio.wav",
            content_type="audio/wav",
        )
        return form

    def _form_fields(self, language: str | None, prompt: str) -> list[tuple[str, str]]:
        """Return the text fields shared by both upload strategies."""
        fields = [("model", self._model.name)]
        if language:
            fields.append((self._model.language_parameter.value, language))
        if self._provider.supports_temperature:
            fields.append(("temperature", str(self._temperature)))
        if self._provider.supports_prompt and prompt:
            if self._provider.key == "mistral":
                # Mistral expects one repeated context_bias field per term.
                fields.extend(
                    ("context_bias", term.strip())
                    for term in prompt.split(",")
                    if term.strip()
                )
            else:
                fields.append(("prompt", prompt))
        if self._provider.supports_response_format:
            fields.append(("response_format", "json"))
        return fields

    def _multipart_preamble(
        self, boundary: str, language: str | None, prompt: str
    ) -> bytes:
        """Build the multipart head: text fields plus the audio part header."""
        parts: list[str] = []
        for name, value in self._form_fields(language, prompt):
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n'
                f"\r\n{value}\r\n"
            )
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{self._file_field}"; '
            f'filename="audio.wav"\r\n'
            f"Content-Type: audio/wav\r\n"
            f"\r\n"
        )
        return "".join(parts).encode()

    async def _capture_stream(
        self,
        stream: AsyncIterable[bytes],
        chunks: list[bytes],
        audio_queue: asyncio.Queue[bytes | BaseException | None],
    ) -> None:
        """Capture audio independently of the HTTP request writer."""
        size = 0
        try:
            async for chunk in stream:
                size += len(chunk)
                chunks.append(chunk)
                if size > self._provider.max_audio_bytes:
                    raise AudioTooLargeError
                await audio_queue.put(chunk)
        except BaseException as err:
            # Propagate capture failures to both the request writer and caller.
            await audio_queue.put(err)
            raise
        finally:
            await audio_queue.put(None)

    async def _collect(
        self, stream: AsyncIterable[bytes], chunks: list[bytes]
    ) -> list[bytes]:
        """Read the remaining audio into ``chunks``, enforcing the size cap."""
        size = sum(len(chunk) for chunk in chunks)
        async for chunk in stream:
            size += len(chunk)
            chunks.append(chunk)
            if size > self._provider.max_audio_bytes:
                raise AudioTooLargeError
        return chunks

    @staticmethod
    async def _read_response_body(
        response: aiohttp.ClientResponse, *, deadline: float | None = None
    ) -> str:
        """Read a bounded response body, optionally before an absolute deadline."""
        if (
            response.content_length is not None
            and response.content_length > MAX_RESPONSE_BODY_BYTES
        ):
            response.release()
            raise ResponseTooLargeError(
                f"Response exceeds {MAX_RESPONSE_BODY_BYTES} bytes"
            )

        async def read_limited() -> bytes:
            data = bytearray()
            while len(data) <= MAX_RESPONSE_BODY_BYTES:
                # A short read is not necessarily EOF. Keep reading so a
                # truncated Content-Length response still raises ClientError.
                chunk = await response.content.read(
                    min(65536, MAX_RESPONSE_BODY_BYTES + 1 - len(data))
                )
                if not chunk:
                    break
                data.extend(chunk)
            return bytes(data)

        try:
            if deadline is None:
                body = await read_limited()
            else:
                async with asyncio.timeout_at(deadline):
                    body = await read_limited()
        except BaseException:
            response.release()
            raise
        if len(body) > MAX_RESPONSE_BODY_BYTES:
            response.release()
            raise ResponseTooLargeError(
                f"Response exceeds {MAX_RESPONSE_BODY_BYTES} bytes"
            )
        # Streaming reads do not populate ClientResponse._body, so
        # get_encoding() cannot compute its fallback. Transcription APIs use
        # UTF-8 unless they explicitly declare another charset.
        try:
            return body.decode(response.charset or "utf-8", errors="replace")
        except LookupError:
            # A malformed charset is a provider protocol detail, not a reason
            # to escape transcription or leak the response cleanup path.
            return body.decode("utf-8", errors="replace")

    async def _parse_response(
        self, response: aiohttp.ClientResponse, *, deadline: float | None = None
    ) -> str | None:
        """Extract transcription text according to the response Content-Type."""
        body = await self._read_response_body(response, deadline=deadline)
        content_type = response.headers.get("Content-Type", "")
        content_type = content_type.partition(";")[0].strip().lower()
        is_json = content_type == "application/json" or content_type.endswith("+json")
        result: Any = None
        if is_json:
            try:
                result = json.loads(body)
            except ValueError:
                # An advertised JSON response must not silently become text;
                # proxy and login pages often arrive with a successful status.
                pass
        elif content_type in ("", "text/plain", "application/octet-stream"):
            try:
                result = json.loads(body)
            except ValueError:
                # Plain text response (e.g. whisper-asr-webservice /asr).
                result = body
        # HTML and all other unrelated media types remain invalid.
        transcription: Any
        if isinstance(result, dict):
            if "text" in result:
                # Transcription endpoint ({"text": "..."})
                transcription = result["text"]
            elif "choices" in result:
                # Chat completions endpoint (e.g. Xiaomi MiMo ASR)
                try:
                    transcription = result["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError):
                    transcription = None
            else:
                transcription = None
        else:
            # A JSON string is valid, but arrays, objects handled above, and
            # scalar JSON values are not transcription responses.
            transcription = result if isinstance(result, str) else None
        if not isinstance(transcription, str):
            _LOGGER.error("Provider returned an invalid response: %s", body[:500])
            return None
        # Empty speech is a valid, successful transcription. None is reserved
        # for transport, protocol, and provider failures.
        return transcription.strip()

    def _learn_file_field(self, name: str) -> None:
        """Remember a recognized multipart audio field the provider expects."""
        if name not in MULTIPART_FILE_FIELDS:
            return
        if name != self._file_field:
            _LOGGER.info(
                "Provider expects the audio in multipart field '%s' instead of '%s'",
                name,
                self._file_field,
            )
            self._file_field = name

    def _disable_streaming(self) -> None:
        """Latch that this provider does not accept streamed uploads."""
        if self._streaming_supported is not False:
            _LOGGER.info(
                "Provider %s does not accept streamed uploads; "
                "using buffered uploads from now on",
                self._provider.name,
            )
            self._streaming_supported = False

    def _streaming_enabled(self) -> bool:
        """Return True if audio should be streamed while it is captured."""
        return (
            self._streaming
            and self._provider.supports_streaming
            # Streaming uploads are implemented for multipart transcription
            # endpoints only; chat completions payloads are always buffered.
            and self._provider.api_style == ApiStyle.TRANSCRIPTIONS
            and self._streaming_supported is not False
        )

    @property
    def streaming_enabled(self) -> bool:
        """Whether streaming is currently effective after learned fallbacks."""
        return self._streaming_enabled()

    @staticmethod
    def _retry_delay(
        response: aiohttp.ClientResponse, *, now: datetime | None = None
    ) -> float:
        """Return the full numeric or HTTP-date Retry-After delay in seconds."""
        value = response.headers.get("Retry-After")
        if value is None:
            return RETRY_DELAY
        try:
            delay = float(value)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(value)
            except (TypeError, ValueError, OverflowError):
                return RETRY_DELAY
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            current_time = now or datetime.now(timezone.utc)
            delay = (retry_at - current_time).total_seconds()
        if not math.isfinite(delay):
            return RETRY_DELAY
        return max(delay, 0.0)
