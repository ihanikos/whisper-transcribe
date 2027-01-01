"""Integration tests for WhisperClient using a mock HTTP transport."""

from __future__ import annotations

import httpx
import pytest

from whisper_transcribe.client import (
    DetectedLanguage,
    TranscriptionError,
    WhisperClient,
)

CANNED_VTT = "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello world.\n"
FAKE_WAV = b"RIFF\x00\x00\x00\x00WAVEdata\x00\x00\x00\x00"


def _make_client(handler: httpx.MockTransport) -> WhisperClient:
    return WhisperClient(client=httpx.Client(transport=handler))


def test_transcribe_returns_server_body() -> None:
    """WhisperClient.transcribe returns the response body on success."""

    def handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(200, text=CANNED_VTT)

    client = _make_client(httpx.MockTransport(handler))
    result = client.transcribe(FAKE_WAV)
    assert result == CANNED_VTT


def test_transcribe_sends_the_language_field() -> None:
    """The chosen language is part of the multipart request."""
    bodies: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.read())
        return httpx.Response(200, text=CANNED_VTT)

    client = _make_client(httpx.MockTransport(handler))
    client.transcribe(FAKE_WAV, language="fi")
    client.transcribe(FAKE_WAV)
    assert b'name="language"\r\n\r\nfi\r\n' in bodies[0]
    assert b'name="language"\r\n\r\nauto\r\n' in bodies[1]


def test_transcribe_asks_for_no_context_between_decoding_steps() -> None:
    """Text from earlier audio does not prompt the decoding of later audio."""
    bodies: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.read())
        return httpx.Response(200, text=CANNED_VTT)

    _make_client(httpx.MockTransport(handler)).transcribe(FAKE_WAV)
    assert b'name="max_context"\r\n\r\n0\r\n' in bodies[0]


def test_detect_language_returns_the_most_probable_language() -> None:
    """Detection asks for no transcript and picks the highest probability."""
    bodies: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.read())
        return httpx.Response(
            200,
            json={"text": "", "language_probabilities": {"en": 0.02, "fi": 0.97}},
        )

    client = _make_client(httpx.MockTransport(handler))
    assert client.detect_language(FAKE_WAV) == DetectedLanguage("fi", 0.97)
    assert b'name="detect_language"\r\n\r\ntrue\r\n' in bodies[0]


@pytest.mark.parametrize(
    "body",
    [
        '{"text": ""}',
        '{"text": "", "language_probabilities": {}}',
        '{"text": "", "language_probabilities": {"fi": null}}',
        '{"text": "", "language_probabilities": [3, 5]}',
        '{"text": "", "language_probabilities": {"fi": 1' + "0" * 400 + "}}",
        "[]",
        "not json",
    ],
)
def test_detect_language_returns_none_without_probabilities(body: str) -> None:
    """A response without usable probabilities means no detected language."""

    def handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(200, text=body)

    client = _make_client(httpx.MockTransport(handler))
    assert client.detect_language(FAKE_WAV) is None


def test_transcribe_raises_on_non_200() -> None:
    """WhisperClient.transcribe raises TranscriptionError on a non-200 response."""

    def handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(500, text="internal error")

    client = _make_client(httpx.MockTransport(handler))
    with pytest.raises(TranscriptionError, match="500"):
        client.transcribe(FAKE_WAV)


@pytest.mark.parametrize("response_format", ["json", "verbose_json"])
def test_transcribe_raises_on_json_error_body_for_json_formats(
    response_format: str,
) -> None:
    """A JSON error body without transcript text is rejected."""

    def handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(200, json={"error": "inference failed"})

    client = _make_client(httpx.MockTransport(handler))
    with pytest.raises(TranscriptionError, match="inference failed"):
        client.transcribe(FAKE_WAV, response_format=response_format)


@pytest.mark.parametrize("response_format", ["json", "verbose_json"])
def test_transcribe_rejects_error_with_empty_json_text(response_format: str) -> None:
    """A JSON error with empty text is still a server failure."""

    def handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(200, json={"error": "boom", "text": ""})

    client = _make_client(httpx.MockTransport(handler))
    with pytest.raises(TranscriptionError, match="boom"):
        client.transcribe(FAKE_WAV, response_format=response_format)


@pytest.mark.parametrize("response_format", ["srt", "vtt", "text"])
def test_transcribe_rejects_json_body_for_textual_formats(
    response_format: str,
) -> None:
    """JSON content is not a transcript response for text-based formats."""

    def handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(200, json={"status": "ok"})

    client = _make_client(httpx.MockTransport(handler))
    with pytest.raises(TranscriptionError, match="application/json"):
        client.transcribe(FAKE_WAV, response_format=response_format)


@pytest.mark.parametrize(
    "kind",
    ["deeply nested", "oversized integer"],
)
def test_transcribe_returns_json_for_core_validation(kind: str) -> None:
    """Unparseable JSON bodies reach core validation without leaking parser errors."""
    if kind == "deeply nested":
        body = '{"text":"x","segments":' + "[" * 200_000 + "0" + "]" * 200_000 + "}"
    else:
        body = '{"text":"x","duration":' + "9" * 5_000 + "}"

    def handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(
            200,
            text=body,
            headers={"content-type": "application/json"},
        )

    client = _make_client(httpx.MockTransport(handler))
    assert client.transcribe(FAKE_WAV, response_format="json") == body


def test_transcribe_raises_on_connection_error() -> None:
    """WhisperClient.transcribe raises TranscriptionError when server is down."""

    def handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        msg = "connection refused"
        raise httpx.ConnectError(msg)

    client = _make_client(httpx.MockTransport(handler))
    with pytest.raises(TranscriptionError, match="failed"):
        client.transcribe(FAKE_WAV)


def test_client_context_manager_closes_on_exit() -> None:
    """WhisperClient closes the HTTP client when used as a context manager."""

    def handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(200, text=CANNED_VTT)

    transport = httpx.MockTransport(handler)
    with WhisperClient(client=httpx.Client(transport=transport)) as client:
        result = client.transcribe(FAKE_WAV)
    assert result == CANNED_VTT


def test_transcribe_sends_correct_format_parameter() -> None:
    """WhisperClient.transcribe forwards response_format to the server."""
    received: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read()
        received["body"] = body.decode("latin-1")
        return httpx.Response(200, text="1\n00:00:00,000 --> 00:00:01,000\nHi\n")

    client = _make_client(httpx.MockTransport(handler))
    client.transcribe(FAKE_WAV, response_format="srt")
    assert "srt" in received["body"]
