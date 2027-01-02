"""HTTP client for the local whisper.cpp ``/inference`` endpoint."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, NamedTuple, Self

import httpx

if TYPE_CHECKING:
    from types import TracebackType

DEFAULT_SERVER_URL = "http://127.0.0.1:8178"

# Large files can take minutes to transcribe; give the server room.
DEFAULT_TIMEOUT_SECONDS = 600.0


AUTO_LANGUAGE = "auto"

# Language codes known to whisper.cpp. The server answers 200 with an unusable
# transcript for any other value, so callers must check a code before sending it.
LANGUAGES: tuple[str, ...] = tuple(
    (  # noqa: SIM905 - a list literal would take 100 lines
        "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo "
        "fr gl gu ha haw he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo "
        "lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si "
        "sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo yue zh"
    ).split(),
)


# The server keeps the fields of a failed request, from any client, and applies
# them to the next one. Every request therefore sends each field that selects
# which audio is decoded or what is returned. Decoder tuning (beam size,
# thresholds, segment length, VAD) is left to the server's own configuration.
_FIXED_FIELDS = {
    "detect_language": "false",
    "translate": "false",
    "offset_t": "0",
    "offset_n": "0",
    "duration": "0",
    "audio_ctx": "0",
    "no_timestamps": "false",
    "diarize": "false",
    "tinydiarize": "false",
    "no_language_probabilities": "false",
    # Without this, each 30-second step is prompted with the text before it.
    # That makes the model repeat itself, and invent text for the short tail at
    # the end of the audio. It also makes the server ignore any prompt.
    "max_context": "0",
}


class DetectedLanguage(NamedTuple):
    """The server's best language guess for a piece of audio."""

    code: str
    probability: float


class TranscriptionError(RuntimeError):
    """Raised when the whisper server cannot be reached or returns an error."""


class WhisperClient:
    """Thin client over the whisper.cpp ``/inference`` endpoint."""

    def __init__(
        self,
        server_url: str = DEFAULT_SERVER_URL,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> None:
        """Create a client targeting ``server_url`` (e.g. ``http://127.0.0.1:8178``)."""
        self._server_url = server_url.rstrip("/")
        self._client = client if client is not None else httpx.Client(timeout=timeout)

    def transcribe(
        self,
        audio: bytes,
        *,
        filename: str = "audio.wav",
        response_format: str = "vtt",
        temperature: float = 0.0,
        language: str = AUTO_LANGUAGE,
    ) -> str:
        """Transcribe in-memory WAV bytes and return the body in ``response_format``.

        Raises:
            TranscriptionError: If the request fails or the server errors.

        """
        return self._post_audio(
            audio,
            {
                "response_format": response_format,
                "temperature": str(temperature),
                "language": language,
            },
            filename=filename,
        )

    def detect_language(self, audio: bytes) -> DetectedLanguage | None:
        """Return the likeliest language at the start of ``audio``.

        The server looks at the first 30 seconds only. Returns None when the
        response carries no usable language probabilities.

        Raises:
            TranscriptionError: If the request fails or the server errors.

        """
        body = self._post_audio(
            audio,
            {
                "response_format": "verbose_json",
                "language": AUTO_LANGUAGE,
                "detect_language": "true",
            },
        )
        try:
            probabilities = json.loads(body)["language_probabilities"]
            code, probability = max(probabilities.items(), key=lambda item: item[1])
            return DetectedLanguage(code, float(probability))
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
            RecursionError,
        ):
            return None

    def _post_audio(
        self,
        audio: bytes,
        data: dict[str, str],
        *,
        filename: str = "audio.wav",
    ) -> str:
        """Post audio with form fields and return the checked response body."""
        url = f"{self._server_url}/inference"
        response_format = data["response_format"]
        files = {"file": (filename, audio, "audio/wav")}
        fields = {**_FIXED_FIELDS, **data}
        try:
            response = self._client.post(url, files=files, data=fields)
        except httpx.HTTPError as exc:
            msg = f"request to {url} failed: {exc}"
            raise TranscriptionError(msg) from exc
        if response.status_code != httpx.codes.OK:
            body = response.text.strip()
            msg = f"whisper server returned {response.status_code}: {body}"
            raise TranscriptionError(msg)
        content_type = response.headers.get("content-type", "")
        if content_type.split(";", maxsplit=1)[0].strip().lower() == "application/json":
            if response_format in ("srt", "vtt", "text"):
                msg = "unexpected application/json response for textual output"
                raise TranscriptionError(msg)
            error_payload: object
            try:
                error_payload = json.loads(response.text)
            except (ValueError, RecursionError):
                error_payload = None
            if (
                isinstance(error_payload, dict)
                and error_payload.get("error") is not None
                and not error_payload.get("text")
            ):
                msg = f"whisper server returned an error: {error_payload['error']}"
                raise TranscriptionError(msg)
        return response.text

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> Self:
        """Enter the runtime context and return the client."""
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """Close the client on context exit."""
        self.close()
